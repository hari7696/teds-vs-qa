"""Analyze matched extensions against executable answers, with page-cluster intervals."""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from .analyse import correct, interval, pairwise, safe_lines, score_rows, scored
from .download import DATA, lines, sha256
from .extension_runs import CONDITIONS, perturb_tables
from .questions import RUN

BASELINE_SHA = {
    "paper/main.tex": "ff9f26b980506bcc32bda387045212b2c4acbce3d2a00a4f6262ac771783fa44",
    "paper/main.pdf": "14b6f51c6a673628be588bdf08ae9fc512cf15acb73612c203ab2c9379825200",
    "results/summary.json": "7425383a7a6e6b4aa5753b6941d0dc9b15164c37241fb35bd84f9927ab4087ed",
    "results/summary-pairs.jsonl": "4be64394356cce9c93b9d39a76db22d028f189c5d98daf5ab179ed54477b53b2",
    "results/verification.json": "10171e9769b2ee013ecbb24819a0e8b4c775dd5d96ad0321ac2c40f35f2a9f31",
    "results/paper_numbers.json": "9767e93c602ca018212464fff5ddf4f925b9d54d6e9d643d01508fb11b2d8a1c",
}


def check_baseline():
    """Verify the two released checkpoint files; retain the other digests as provenance only."""
    for name in ("summary.json", "summary-pairs.jsonl"):
        if sha256(RUN / name) != BASELINE_SHA[f"results/{name}"]:
            raise ValueError(f"Frozen 50-page checkpoint changed: {name}")
    return BASELINE_SHA


def execution(path):
    tally = Counter()
    models = set()
    accept = {}
    for row in safe_lines(path):
        tally["rows"] += 1
        tally.update(row.get("errors", []))
        if row.get("status") == 200:
            models.add((row["deployment"], row.get("response_model") or ""))
        if ok(row) or row["id"] not in accept:
            accept[row["id"]] = row
    for row in accept.values():
        tally[row.get("skipped") or ("transport_failure" if not ok(row) else
            "format_failure" if row.get("answers") is None else "decoded")] += 1
    return accept.values(), dict(tally), sorted(models)


def ok(log):
    return bool(log and (log.get("skipped") or log.get("status") == 200))


def judge_value(val):
    text = str(val).strip()
    return int(text) / 10 if text in {str(n) for n in range(11)} else None


def boot_rate(rows, reps=2000):
    values = np.asarray(rows, dtype=float)
    if not len(values) or values[:, 1].sum() <= 0:
        return None, None
    rng = np.random.default_rng(45655)
    weights = rng.multinomial(len(values), np.full(len(values), 1/len(values)), size=reps)
    totals = weights @ values
    valid = totals[:, 1] > 0
    return (float(values[:, 0].sum() / values[:, 1].sum()),
            interval(totals[valid, 0] / totals[valid, 1]).tolist())


def judge(rows, systems, reader, qa_readers):
    logs, counts, models = execution(RUN / f"extension-judge-{reader}.jsonl")
    values, cases = {}, Counter()
    for log in logs:
        for item_id, x in log["items"].items():
            key = (x["page"], x["table"], x["system"])
            if key in values:
                continue
            category = log.get("skipped") or ("rated" if ok(log) else "transport_failure")
            val = (0. if category == "unmatched" else
                   judge_value((log.get("answers") or {}).get(item_id)) if category == "rated" else None)
            if category == "rated" and val is None:
                category = "invalid_or_missing_score"
            cases[category] += 1
            values[key] = val
    teds = {(x["page"], t["table"], x["system"]): t["teds"]
            for x in lines(RUN / "metrics-teds.jsonl") for t in x.get("tables", [])}
    qa = {r: score_rows(safe_lines(RUN / f"reader-{r}.jsonl")) for r in qa_readers}
    tables = {(x["page"], q["table"]): [] for x in rows for q in x["questions"] if q["op"] != "lookup"}
    for row in rows:
        for q in row["questions"]:
            if q["op"] != "lookup":
                tables[row["page"], q["table"]].append(q)
    data = {}
    for r, qlogs in qa.items():
        by_page = defaultdict(list)
        question_count = 0
        a, b = np.triu_indices(len(systems), k=1)
        for (page, table), qs in tables.items():
            keys = [(page, table, s) for s in systems]
            v, t = [values.get(k) for k in keys], [teds.get(k) for k in keys]
            source = [qlogs.get((page, s)) for s in systems]
            if None in v or None in t or not all(ok(log) for log in source):
                continue
            question_count += len(qs)
            by_page[page].append(np.column_stack([v, t, [scored(x, qs).mean() for x in source]]))
        if len(by_page) < 5:
            continue
        vote = defaultdict(list)
        for records in by_page.values():
            arr = np.array(records)
            signs = np.sign(arr[:, a, :] - arr[:, b, :])
            common = (signs != 0).all(axis=2)
            for m, i in [("judge", 0), ("teds", 1)]:
                eligible = (signs[:, :, i] != 0) & (signs[:, :, 2] != 0)
                same = signs[:, :, i] == signs[:, :, 2]
                vote[f"{m}_all"].append([np.sum(same & eligible), np.sum(eligible)])
                vote[f"{m}_common"].append([np.sum(same & common), np.sum(common)])
            vote["judge_minus_teds_common"].append([
                np.sum((signs[:, :, 0] == signs[:, :, 2]) & common)
                - np.sum((signs[:, :, 1] == signs[:, :, 2]) & common), np.sum(common)])
        n = np.array([len(v) for v in by_page.values()])
        sums = np.array([np.sum(v, axis=0) for v in by_page.values()])
        agg, _, _ = pairwise(sums, n, ["judge", "teds"], [r], systems, 2000, 0)
        data[r] = {"pages": len(by_page), "tables": int(n.sum()), "questions": question_count,
                       "opportunities": question_count * len(systems), "parser_metrics": agg[r]["metrics"],
                       "within_table": {k: dict(zip(
                           ("rate", "ci", "numerator", "decisions"),
                           (*boot_rate(v), *np.asarray(v).sum(axis=0).tolist()), strict=True))
                           for k, v in vote.items()}}
    return {"models": models, "execution": counts, "sites": dict(cases), "planned_sites": len(tables)*len(systems),
                "planned_pages": len(rows), "planned_tables": len(tables), "readers": data}, values


def effective_blocks(logs):
    """Use a repaired block only with its repaired gold/treatment counterpart."""
    paired_repairs = defaultdict(list)
    base = {log["id"]: log for log in logs if "supersedes" not in log}
    for log in logs:
        if "repair_pair" in log:
            paired_repairs[log["repair_pair"]].append(log)
    for repairs in paired_repairs.values():
        if len(repairs) == 2 and all(ok(log) and log.get("answers") is not None for log in repairs):
            for log in repairs:
                original = base[log["supersedes"]]
                assert original["condition"] == log["condition"] and original["items"] == log["items"]
                base[log["supersedes"]] = log
    return base


def perturb(rows, reader, limit):
    plan, eligible = perturb_tables(rows, limit)
    qs = {(row["page"], q["table"], q["id"]): q for row in rows for q in row["questions"]}
    logs, counts, models = execution(RUN / f"extension-perturb-{reader}.jsonl")
    base = effective_blocks(logs)
    effective = Counter("transport_failure" if not ok(log) else "format_failure"
                        if log.get("answers") is None else "decoded" for log in base.values())
    effective["repaired_blocks"] = sum("repair_pair" in log for log in base.values())
    values, failed = {}, Counter()
    for log in base.values():
        condition = log["condition"]
        if not ok(log) or log.get("skipped"):
            failed[condition] += len(log["items"])
            continue
        for item_id, x in log["items"].items():
            key = (x["page"], x["table"], x["question"])
            answer = (log.get("answers") or {}).get(item_id)
            values[condition, key] = int(correct(answer, qs[key]))
    out = {}
    for cond in CONDITIONS[1:]:
        by_page = defaultdict(lambda: np.zeros(3, dtype=int))
        measured, planned_questions = 0, 0
        for info, _, _, questions in plan[cond]:
            page = info["page"]
            keys = [(page, info["table"], q["id"]) for q in questions]
            planned_questions += len(keys)
            if not all((c, k) in values for c in (cond, f"gold:{cond}") for k in keys):
                continue
            measured += 1
            by_page[page] += [sum(values[cond, k] for k in keys),
                              sum(values[f"gold:{cond}", k] for k in keys), len(keys)]
        v = list(by_page.values())
        t, g, n = np.sum(v, axis=0).tolist() if v else [0, 0, 0]
        delta, ci = boot_rate([(x-y, z) for x, y, z in v])
        out[cond] = {"eligible_tables": eligible.get(cond + "_eligible", 0),
                         "over_cap": eligible.get(cond + "_over_cap", 0), "selected_tables": len(plan[cond]),
                         "matched_tables": measured, "matched_pages": len(by_page), "planned_questions": planned_questions,
                         "matched_questions": n, "correct_variant": t, "correct_control": g, "gap": delta, "ci": ci}
    by_page = defaultdict(lambda: np.zeros(3, dtype=int))
    for info, _, _, questions in plan["span_loss"]:
        page = info["page"]
        for q in questions:
            key = (page, info["table"], q["id"])
            if ("span_loss", key) in values and ("span_repeat", key) in values:
                by_page[page] += [values["span_loss", key], values["span_repeat", key], 1]
    direct = list(by_page.values())
    a, b, n = np.sum(direct, axis=0).tolist() if direct else [0, 0, 0]
    estimate, ci = boot_rate([(x-y, z) for x, y, z in direct])
    return {"models": models, "execution": counts, "effective_execution": dict(effective),
            "failed_question_opportunities": dict(failed), "conditions": out,
            "span_loss_vs_repeat": {"pages": len(direct), "questions": n, "correct_loss": a, "correct_repeat": b,
                                    "gap": estimate, "ci": ci}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--judge", default="astra")
    cli.add_argument("--judge-pages", type=int, default=30)
    cli.add_argument("--judge-qa", nargs="+", default=["terra", "claude", "sol"])
    cli.add_argument("--perturb-readers", nargs="+", default=["sol56"])
    cli.add_argument("--limit", type=int, default=300)
    cli.add_argument("--reader-limit", action="append", default=[], metavar="READER=LIMIT")
    args = cli.parse_args()
    baseline = check_baseline()
    rows = list(lines(RUN / "questions.jsonl"))
    systems = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["qa"][:10]
    ju, _ = judge(rows[:args.judge_pages], systems, args.judge, args.judge_qa)
    limits = {r: int(n) for r, n in (item.split("=", 1) for item in args.reader_limit)}
    result = {"baseline_sha256": baseline, "judge": ju,
              "perturb": {r: perturb(rows, r, limits.get(r, args.limit)) for r in args.perturb_readers},
              "page_cluster_bootstrap": {"replicates": 2000, "extension_seed": 45655, "rank_seed": 12497}}
    (RUN / "extension-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"judge": ju["sites"], "perturb": {
        r: v["conditions"] for r, v in result["perturb"].items()}}), flush=True)


if __name__ == "__main__":
    main()
