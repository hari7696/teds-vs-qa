"""Generate the canonical IEEE tables and figure from pinned measured snapshots."""
import argparse
import json
from pathlib import Path

from .decision_replay import CASE_SYSTEMS, OPS, POLICIES, READERS
from .download import ROOT
from .download import sha256 as digest
from .extension_analysis import check_baseline
from .questions import RUN
from .render import CONDITION, LABEL, LABELS, emit, gap_figure, interval_pp, pct, tabular

PAPER = ROOT / "generated"
DUAL = "terra-claude-120"
BASE = "summary"
SOL = "sol-50-matched"
DECISION = "decision-replay"
POLICY_LABELS = ("TEDS", "GTRM", "Tables v2", "Exact binding", "Calibration QA", "Published v1 incumbent", "Hindsight")
OP_LABELS = ("Sum", "Absolute difference", "Larger value", "Ratio", "Positive count")


def read(name):
    return json.loads((RUN / f"{name}.json").read_text(encoding="utf-8"))


def n_questions(result):
    return sum(result["question_counts"].values())


def pp(value):
    return f"{100*value:+.1f}"


def interval_pct(value):
    return "--" if value is None else f"[{pct(value[0])}, {pct(value[1])}]"


def calibrated_rows(snapshot):
    readers = snapshot["results"]
    rows = []
    first = next(iter(readers.values()))["metrics"]
    for metric, label in LABELS.items():
        values = [reader["metrics"][metric] for reader in readers.values()]
        rows.append([label, first[metric]["metric_significant"],
                     *(str(m["equivalent_significant"]) for m in values),
                     *(str(m["unresolved"]) for m in values),
                     *(f"{m['missed']}/{m['qa_significant']}" for m in values),
                     *(pct(m["regret"]) for m in values)])
    return rows


def decision_content(replay):
    choices, ops = replay["selection"], replay["operations"]
    selectors = []
    for policy, label in zip(POLICIES, POLICY_LABELS, strict=True):
        row = [label]
        for reader in READERS:
            cell = choices[reader][policy]
            row.extend([pct(cell["qa"]), f"{100*cell['regret']:.1f}",
                        "--" if policy in ("cal_qa", "hindsight") else
                        f"{pp(cell['versus_cal_qa'])} {interval_pp(cell['versus_cal_qa_ci'])}"])
        selectors.append(row)
    operations = []
    for op, label in zip(OPS, OP_LABELS, strict=True):
        row = [label, ops[op]["terra"]["questions"]]
        for reader in READERS:
            cell = ops[op][reader]
            row.extend([cell["teds_agrees"], cell["gtrm_agrees"], cell["common_pairs"],
                        f"{pp(cell['gtrm_minus_teds'])} {interval_pp(cell['gtrm_minus_teds_ci'])}"])
        operations.append(row)
    c, t = choices["claude"], choices["terra"]
    case = replay["audited_example"]
    gemini, pulse = (case["parsers"][s] for s in CASE_SYSTEMS)

    def r(cells):
        return f"{100*cells['regret']:.1f} pp {interval_pp(cells['regret_ci'])}"

    def p(cells):
        return pct(cells["equal_document_qa"]) + r"\%"

    incumbent, llama, pulse_id = replay["shortlist"][0], "llamaparse_agentic_plus", CASE_SYSTEMS[1]
    largest = max(replay["folds"], key=lambda fold: fold["test_tables"])
    assert incumbent.startswith("anthropic_opus")
    for policies in choices.values():
        assert all(policies[m]["selection_histogram"] == {incumbent: replay["documents"]}
                   for m in ("teds", "next_page", "bind"))
        assert policies["gtrm"]["selection_histogram"] == {llama: replay["documents"]-1, incumbent: 1}
    assert largest["choices"]["terra"]["gtrm"] == incumbent and largest["choices"]["claude"]["cal_qa"] == pulse_id
    assert t["cal_qa"]["most_picked"] == c["cal_qa"]["most_picked"] == llama
    return {
        "DecisionDocs": replay["documents"], "DecisionLargestPages": replay["largest_group_pages"],
        "DecisionLargestTables": replay["largest_group_tables"], "DecisionDraws": f"{replay['bootstrap']['draws']:,}",
        "DecisionEffDocs": f"{replay['effective_table_weight_documents']:.1f}",
        "DecisionTrainRange": "--".join(map(str, replay["calibration_tables_range"])),
        "DecisionPicks": (f"TEDS, Tables v2, and exact binding selected Opus in all {replay['documents']} folds. "
                          f"GTRM selected LlamaParse Agentic Plus in {t['gtrm']['most_picked_folds']} folds "
                          "and selected Opus when the largest group was held out. "
                          f"Calibration QA chose LlamaParse in {t['cal_qa']['most_picked_folds']} Terra and "
                          f"{c['cal_qa']['most_picked_folds']} Claude folds; Pulse Ultra 2 was the exception for "
                          "Claude, on that same largest group."),
        "DecisionRegret": (f"TEDS's regret relative to document hindsight was {r(t['teds'])} for Terra and "
                           f"{r(c['teds'])} for Claude (pointwise 95\\% intervals). For GTRM it was "
                           f"{r(t['gtrm'])} and {r(c['gtrm'])}, respectively."),
        "DecisionEqualDocs": (f"With each document group weighted equally at test time, TEDS, GTRM and "
                              f"calibration QA scored {p(t['teds'])}, {p(t['gtrm'])} and {p(t['cal_qa'])} for Terra, "
                              f"and {p(c['teds'])}, {p(c['gtrm'])} and {p(c['cal_qa'])} for Claude."),
        "DecisionCaseScores": (f"TEDS preferred Gemini ({gemini['teds']:.4f} vs. {pulse['teds']:.4f}); "
                               f"GTRM preferred Pulse ({pulse['gtrm']:.4f} vs. {gemini['gtrm']:.4f}). "
                               f"Terra returned {float(gemini['answers']['terra']):.2f} from both. Claude returned "
                               f"{float(gemini['answers']['claude']):.2f} from Gemini and "
                               f"{float(pulse['answers']['claude']):.2f} from Pulse."),
        "MainSelection": tabular(
            "lrrlrrl", r" & \multicolumn{3}{c}{Terra} & \multicolumn{3}{c}{Claude} \\" "\n"
            r"Policy & QA & Regret & vs.\ cal.\ QA [95\% CI] & QA & Regret & vs.\ cal.\ QA [95\% CI]", selectors),
        "MainOperations": tabular(
            "lrrrrlrrrl", r" & & \multicolumn{4}{c}{Terra} & \multicolumn{4}{c}{Claude} \\" "\n"
            r"Operation & Qs & T & G & $n$ & G $-$ T (pp) [95\% CI] & T & G & $n$ & G $-$ T (pp) [95\% CI]",
            operations),
    }


def generate(flash_name):
    PAPER.mkdir(exist_ok=True)
    baseline = check_baseline()
    d, b, f, s = (read(name) for name in (DUAL, BASE, flash_name, SOL))
    x, offline, gold = (read(name) for name in ("extension-summary", "offline-coverage", "gold-consensus"))
    audit_path = ROOT / "audit" / "aggregate.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    confirmed, conservative = (read(name) for name in ("author-confirmed-120", "author-worst-case-120"))
    replay_results = read(DECISION)
    assert d["pages"] == 120 and list(d["results"]) == ["terra", "claude"]
    assert (replay_results["pages"], replay_results["tables"], replay_results["questions"]) == (
        d["pages"], d["tables"], n_questions(d))
    assert 15 <= f["pages"] <= d["pages"] and list(f["results"]) == ["terra", "claude", "flash"]
    assert d["matched_page_coverage"][:f["pages"]] == f["matched_page_coverage"]
    assert b["pages"] == s["pages"] == 50
    assert audit["count"] == sum(audit["counts"].values()) == 100
    for case, mode in ((confirmed, "confirmed"), (conservative, "worst-case")):
        inputs = case["author_audit_exclusion"]
        assert inputs["mode"] == mode and case["pages"] == 120
        assert n_questions(d) - n_questions(case) == inputs["removed_questions"]
    full = f["pages"] == d["pages"]
    primary = f if full else d
    primary_name = flash_name if full else DUAL
    readers = list(primary["results"])
    short_labels = {"terra": "T", "claude": "C", "flash": "F"}

    replay = []
    for label, snapshot, members in [("50-page checkpoint", b, list(b["results"])),
                                     ("50-page deployment", s, ["sol"]),
                                     ("120-page replay", d, list(d["results"])),
                                     ("Matched Flash", f, list(f["results"]) if not full else ["flash"])]:
        for r in members:
            card = snapshot["results"][r]
            m = card["metrics"]["teds"]
            replay.append([label, LABEL[r], snapshot["pages"], snapshot["tables"], n_questions(snapshot),
                           m["metric_significant"], m["equivalent_significant"], m["unresolved"],
                           pct(card["median_qa_ci_half_width"]), interval_pct(m["equivalence_rate_ci"])])

    controls = []
    for r, card in d["controls"].items():
        log = d["execution"][r]
        controls.append([LABEL[r], *[f"{card[f'{c}_correct']}/{card[f'{c}_n']}" for c in ("native", "gold", "none")],
                         log.get("format_failure", 0), log.get("transport_failure", 0), log.get("skipped", 0)])

    family = []
    for label, snapshot, members in [("120 pages", d, ["terra", "claude"]),
                                     ("Flash slice", f, ["flash"]), ("Sol slice", s, ["sol"])]:
        for r in members:
            for kind, k in [("Own", "same_family"), ("Both", "common_exclusion")]:
                item = snapshot["family_sensitivity"][r][k]
                m = item["metrics"]["teds"]
                family.append([label, LABEL[r], kind, item["pairs"], m["metric_significant"],
                               m["equivalent_significant"], m["unresolved"]])

    j = x["judge"]
    judged = []
    for r, card in j["readers"].items():
        w = card["within_table"]
        judge, teds, diff = (w[k] for k in ("judge_common", "teds_common", "judge_minus_teds_common"))
        judged.append([LABEL[r], f"{judge['numerator']}/{judge['decisions']}",
                       f"{teds['numerator']}/{teds['decisions']}", f"{pp(diff['rate'])} {interval_pp(diff['ci'])}"])
    rewrites = []
    for key, arm in x["perturb"].items():
        for condition, row in arm["conditions"].items():
            rewrites.append([LABEL[key], CONDITION[condition], row["matched_tables"], row["matched_pages"],
                             row["matched_questions"], f"{row['correct_variant']}/{row['correct_control']}",
                             f"{pp(row['gap'])} {interval_pp(row['ci'])}"])
    rewrite_intervals = [v["ci"] for arm in x["perturb"].values() for v in arm["conditions"].values()]
    rewrite_two_pp = all(ci and ci[0] > -.02 and ci[1] < .02 for ci in rewrite_intervals)

    n = d["supplemental"]["terra:normalised_native"]
    ext = d["external"]["ohr-terra"]
    h1 = {r: primary["results"][r]["metrics"]["teds"] for r in readers}
    gtrm = {r: d["results"][r]["metrics"]["gtrm"] for r in ("terra", "claude")}
    flash_teds = f["results"]["flash"]["metrics"]["teds"]
    labels = ["Metric", "Sig."] + [
        rf"\multicolumn{{{len(readers)}}}{{c}}{{{text}}}" for text in
        ("Equivalent", "Unresolved", "Missed/QA sig.", "Regret (pp)")]
    label_row = ["", ""] + [short_labels[r] for r in readers]*4
    joined = " & ".join(labels) + r" \\" + "\n" + " & ".join(label_row)
    checkpoints = [
        f"{LABEL[r]}: {m['equivalent_significant']}/{m['metric_significant']} equivalent, "
        f"{m['unresolved']}/{m['metric_significant']} unresolved" for r, m in h1.items()
    ]
    if full:
        interpretation = ("All three independent reader families reached the 120-page scope. "
                          "The planned three-family comparison therefore applies to this matched prefix, "
                          "not to the full 503-page release. ")
    else:
        interpretation = ("Only two families reached 120 pages. The Flash prefix is a matched sensitivity, "
                          "not a third vote at 120 pages. ")
    below = sum(m["equivalence_rate"] is not None and m["equivalence_rate"] < .15 for m in h1.values())
    above = sum(m["equivalence_rate"] is not None and m["equivalence_rate"] >= .30 for m in h1.values())
    if above >= 2:
        interpretation += "On this scope the observed rates reach the idea card's support threshold on at least two readers."
    elif below >= 2:
        interpretation += ("On this scope at least two reader point estimates are below 15\\%, "
                           "the idea card's negative decision threshold. This is a negative point-count result, "
                           "not evidence that unresolved gaps are consequential.")
    else:
        interpretation += "The observed counts do not meet either two-reader threshold on this scope."
    audit_labels = audit["counts"]
    bounds = audit["gate"]
    audit_decision = {"not_exceeded": "did not exceed", "exceeded": "exceeded",
                      "inconclusive": "could not resolve"}[bounds["decision"]]
    same_teds = all(
        test["results"][r]["metrics"]["teds"][k] == d["results"][r]["metrics"]["teds"][k]
        for test in (confirmed, conservative) for r in d["results"]
        for k in ("metric_significant", "equivalent_significant", "unresolved", "qa_significant", "missed", "reversed"))

    numeric = {
        "MainPages": d["pages"], "MainTables": d["tables"], "MainLargeTables": d["large_tables"],
        "MainQs": n_questions(d), "MainParsers": len(d["systems"]), "MainMetrics": len(d["metrics"]),
        "MainOpportunities": f"{sum(v['native_n'] for v in primary['controls'].values()):,}",
        "MainReaderCount": len(readers), "MainMetricReaders": ", ".join(f"{short_labels[r]}={LABEL[r]}" for r in readers),
        "MainBReps": primary["bootstrap"]["reps"], "MainOuter": primary["bootstrap"]["outer"],
        "MainInner": primary["bootstrap"]["inner"], "MainTeds": "; ".join(checkpoints),
        "MainHOne": interpretation, "FlashPages": f["pages"], "FlashTables": f["tables"],
        "FlashQs": n_questions(f), "FlashOpportunities": f"{f['controls']['flash']['native_n']:,}",
        "FlashTeds": (f"{flash_teds['equivalent_significant']}/{flash_teds['metric_significant']} equivalent and "
                      f"{flash_teds['unresolved']}/{flash_teds['metric_significant']} unresolved"),
        "MainGT": "; ".join(f"{LABEL[r]} {m['missed']}/{m['qa_significant']}" for r, m in gtrm.items()),
        "MainGTEq": "; ".join(f"{LABEL[r]} {m['equivalent_significant']}/{m['metric_significant']}"
                             for r, m in gtrm.items()),
        "OfflinePages": offline["source_pages"],
        "OfflineFast": f"{offline['modes']['fast']['scored_page_parser_units']:,}",
        "OfflineTEDS": f"{offline['modes']['teds']['scored_page_parser_units']:,}",
        "NormText": (f"On {n['pages']} pages, normalized HTML yielded {n['correct_rewritten']:,}/{n['total']:,} "
                     f"correct versus {n['correct_base']:,}/{n['total']:,} for native outputs "
                     f"({pp(n['gap'])} pp, 95\\% CI {interval_pp(n['gap_ci'])})."),
        "ExternalText": (f"On {ext['pages']} pages, Terra answered {ext['correct']['MinerU']}/{ext['questions']} "
                         f"correctly from MinerU, {ext['correct']['Qwen2.5-VL']}/{ext['questions']} from Qwen2.5-VL, "
                         f"and {ext['correct']['gt']}/{ext['questions']} from gold. MinerU minus Qwen was "
                         f"{pp(ext['mineru_minus_qwen'])} pp (95\\% CI {interval_pp(ext['mineru_minus_qwen_ci'])})."),
        "GoldText": (f"For {gold['pages']} pages, {gold['operands_with_minimum_bindings']} of {gold['checked_operands']} "
                     f"operands had at least {gold['minimum']} exactly keyed bindings; {len(gold['observations'])} "
                     "showed alternate-number consensus."),
        "AuditText": (f"The author labeled all {audit['count']} frozen sample questions: {audit_labels['valid']} valid, "
                      f"{audit_labels['error']} error, {audit_labels['ambiguous']} ambiguous, and "
                      f"{audit_labels['unverifiable']} unverifiable or withdrawn. The confirmed-to-worst-case "
                      f"error range was {bounds['confirmed']}--{bounds['worst_case']}\\% with denominator "
                      f"{audit['count']}; this {audit_decision} the strict greater-than-10\\% gate."),
        "AuditSensitivity": (
            "The confirmed-error and conservative exclusions removed "
            f"{confirmed['author_audit_exclusion']['removed_questions']} and "
            f"{conservative['author_audit_exclusion']['removed_questions']} matched questions, respectively. "
            + ("Neither changed the reported TEDS pair counts for Terra or Claude."
               if same_teds else "See the separate sensitivity artifacts for changes in TEDS pair counts.")),
        "JudgeText": (f"On {j['planned_pages']} pages ({j['planned_tables']} tables), {j['sites']['rated']} rated units "
                      f"and {j['sites']['unmatched']} unmatched zeros covered all {j['planned_sites']} planned units."),
        "JudgeQs": j["readers"]["terra"]["questions"],
        "RewriteText": ("All eight pointwise intervals were within $\\pm2$ pp."
                        if rewrite_two_pp else "Some pointwise intervals extended beyond $\\pm2$ pp."),
    }
    tables = {
        "MainPairs": tabular("lr" + "r"*(4*len(readers)), joined, calibrated_rows(primary)),
        "MainReplay": tabular("llrrrrrrrl",
                              "Set & Reader & Pages & Tables & Qs & Sig. & Eq. & Unres. & Half-w. & Eq. rate CI (\\%)",
                              replay),
        "MainControls": tabular("lrrrrrr", "Reader & Native & Gold & No table & Non-JSON & API fail & Skip", controls),
        "MainFamily": tabular("lllrrrr", "Scope & Reader & Drop & Pairs & Sig. & Eq. & Unres.", family),
        "MainJudge": tabular("lrrl", "QA reader & Judge & TEDS & Difference (pp)", judged),
        "MainRewrites": tabular("llrrrrl", "Reader & Rewrite & Tables & Pages & Qs & Correct (R/G) & Gap (pp)", rewrites),
    }
    decision = decision_content(replay_results)
    emit(PAPER / "main-data.tex", {k: str(v) for k, v in (numeric | tables | decision).items()})
    pairs = RUN / f"{primary_name}-pairs.jsonl"
    (PAPER / "main-gap.tex").write_text(gap_figure(pairs, readers), encoding="utf-8", newline="\r\n")
    inputs = [RUN / f"{name}.json" for name in (DUAL, BASE, flash_name, SOL, "extension-summary", "offline-coverage",
                                               "gold-consensus", "author-confirmed-120", "author-worst-case-120", DECISION)]
    provenance = {
        "primary_snapshot": primary_name, "flash_snapshot": flash_name, "flash_pages": f["pages"],
        "baseline_sha256": baseline, "numbers": numeric,
        "input_sha256": {p.name: digest(p) for p in (*inputs, pairs, audit_path)},
        "generated_sha256": {p.name: digest(p) for p in (PAPER / "main-data.tex", PAPER / "main-gap.tex")},
    }
    (RUN / "paper-numbers.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Main draft: {primary_name}, Flash matched pages = {f['pages']}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--flash-snapshot", default="flash-main-matched", type=lambda x: Path(x).stem)
    generate(cli.parse_args().flash_snapshot)
