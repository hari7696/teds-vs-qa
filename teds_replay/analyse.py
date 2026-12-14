"""Score QA and calibrate immutable reader/metric artifacts without API calls."""
import argparse
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

import numpy as np
from scipy.stats import kendalltau

from .download import DATA, lines
from .questions import RUN, clean, number

METRICS = ("teds", "teds_s", "grits", "grits_top", "trm", "gtrm", "next_page",
           "bind", "survival", "page_ned", "teds_canon")
MARGIN = 0.02


def correct(value, question):
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    actual, ref = clean(value), clean(question["answer"])
    if question.get("textual"):
        return actual.casefold() == ref.casefold()
    def parsed(text):
        n = number(text)
        if n is None and re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d{1,3}", text):
            try:
                return Decimal(text), ""
            except InvalidOperation:
                return None
        return n
    ref_n, actual_n = parsed(ref), parsed(actual)
    if not ref_n and not actual_n:
        return actual.casefold() == ref.casefold()
    if not ref_n or not actual_n:
        return False
    a, a_unit = actual_n
    r, r_unit = ref_n
    if a_unit and r_unit and a_unit != r_unit or question.get("op") == "ratio" and a_unit:
        return False
    return abs(a - r) <= max(Decimal("1e-8"), abs(r) * Decimal(".001"))


def safe_lines(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise


def score_rows(logs):
    finished = {}
    for row in logs:
        key = (row["page"], row["condition"])
        if row.get("status") == 200 or row.get("skipped") or key not in finished:
            finished[key] = row
    return finished


def scored(log, questions):
    answers = log.get("answers") or {}
    return np.array([correct(answers.get(q["id"]), q) for q in questions], dtype=float)


def pair_delta(x, pairs):
    a, b = zip(*pairs)
    return x[..., list(a), :] - x[..., list(b), :]


def mean_draw(weights, sums, counts):
    return ((weights @ sums.reshape(len(sums), -1)) /
            (weights @ counts[:, None])).reshape(-1, *sums.shape[1:])


def classify(mi, qa):
    def significant(x):
        return (x[0] > 0) | (x[1] < 0)
    m, q = significant(mi), significant(qa)
    eq = (qa[0] > -MARGIN) & (qa[1] < MARGIN)
    same = (mi[0] > 0) == (qa[0] > 0)
    counters = {"metric_significant": int(m.sum()), "qa_significant": int(q.sum()),
                    "qa_equivalent": int(eq.sum()), "equivalent_significant": int((m & eq).sum()),
                    "missed": int((~m & q).sum()), "reversed": int((m & q & ~same).sum()),
                    "directional": int((m & q & same).sum()),
                    "unresolved": int((m & ~q & ~eq).sum())}
    return counters


def fraction(a, b):
    return a / b if b else None


def rates(counts):
    return [fraction(counts["equivalent_significant"], counts["metric_significant"]),
            fraction(counts["missed"], counts["qa_significant"])]


def interval(draws):
    return np.quantile(draws, [.025, .975], axis=0)


def json_interval(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return interval(values).tolist() if len(values) >= 20 else None


def pairwise(sums, counts, metric_names, reader_names, systems, reps, outer, shortlist_size=10):
    n_pages = len(sums)
    k = len(metric_names)
    rng = np.random.default_rng(12497)
    p = np.full(n_pages, 1 / n_pages)
    pairs = list(itertools.combinations(range(shortlist_size), 2))
    a, b = zip(*pairs)
    mu = sums.sum(axis=0) / counts.sum()
    draw = mean_draw(rng.multinomial(n_pages, p, size=reps), sums, counts)
    d = pair_delta(draw, pairs)
    ci = interval(d)
    secondary = defaultdict(list)
    defined_draws = defaultdict(list)
    if outer:
        for sampled in rng.multinomial(n_pages, p, size=outer):
            draws = mean_draw(rng.multinomial(n_pages, sampled / n_pages, size=199), sums, counts)
            inner = interval(pair_delta(draws, pairs))
            for r, reader in enumerate(reader_names):
                observed = [rates(classify(inner[:, :, m], inner[:, :, k+r])) for m in range(k)]
                for metric, (eq, miss) in zip(metric_names, observed, strict=True):
                    secondary[(reader, metric, "eq")].append(eq)
                    secondary[(reader, metric, "miss")].append(miss)
                if "teds" in metric_names and "gtrm" in metric_names:
                    x, y = [observed[metric_names.index(m)][0] for m in ("gtrm", "teds")]
                    defined_draws[reader].append(x-y if x is not None and y is not None else None)
    result = {}
    pair_rows = []
    for r, reader in enumerate(reader_names):
        rpos = k+r
        q = mu[:, rpos]
        best = int(np.argmax(q[:shortlist_size]))
        card = result.setdefault(reader, {"qa_best": systems[best], "metrics": {},
                                              "qa_means": dict(zip(systems, q.tolist(), strict=True)),
                                              "median_qa_ci_half_width": float(np.median(
                                                  (ci[1, :, rpos]-ci[0, :, rpos])/2))})
        for m, name in enumerate(metric_names):
            c = classify(ci[:, :, m], ci[:, :, rpos])
            eq, miss = rates(c)
            winner = int(np.argmax(mu[:shortlist_size, m]))
            taus = kendalltau(mu[:shortlist_size, m], q[:shortlist_size]).statistic
            regret = float(q[best]-q[winner])
            shortlist = np.array(list(itertools.combinations(range(shortlist_size), 3)))
            shortlist_regret = float(np.mean(q[shortlist].max(axis=1) -
                                             q[shortlist[np.arange(len(shortlist)), mu[shortlist, m].argmax(axis=1)]]))
            rep_best = draw[:, :shortlist_size, rpos].max(axis=1)
            rep_choice = draw[:, :shortlist_size, m].argmax(axis=1)
            regret_ci = interval(rep_best - draw[np.arange(len(draw)), rep_choice, rpos]).tolist()
            card["metrics"][name] = dict(**c, equivalence_rate=eq, miss_rate=miss,
                                          equivalence_rate_ci=json_interval(secondary[(reader, name, "eq")]),
                                          miss_rate_ci=json_interval(secondary[(reader, name, "miss")]),
                                          regret=regret, regret_ci=regret_ci, shortlist_regret=shortlist_regret,
                                          tau=float(taus) if np.isfinite(taus) else None, metric_best=systems[winner])
            for i, (u, v) in enumerate(zip(a, b, strict=True)):
                pair_rows.append({"reader": reader, "metric": name, "a": systems[u], "b": systems[v],
                                      "metric_gap": float(mu[u, m]-mu[v, m]), "metric_ci": ci[:, i, m].tolist(),
                                      "qa_gap": float(q[u]-q[v]), "qa_ci": ci[:, i, rpos].tolist()})
        card["gtrm_minus_teds_equivalence_ci"] = json_interval(defined_draws[reader])
    return result, pair_rows, mu


READER_PROVIDER = {"terra": "openai", "sol": "openai", "astra": "openai", "sol56": "openai",
                   "claude": "anthropic", "flash": "deepseek", "grok": "xai"}


def family_sensitivity(sums, counts, metric_names, readers, systems, reps):
    base = systems[:10]
    # Positive-ID mappings only; opaque pipelines' upstream models are not inferred.
    providers = {s: s.split("_", 1)[0] for s in base if s.startswith(("openai_", "anthropic_"))}
    all_matches = {s for s in base if providers.get(s) in {READER_PROVIDER[r] for r in readers}}
    result = {}
    for i, reader in enumerate(readers):
        row = result.setdefault(reader, {})
        own = {s for s in base if providers.get(s) == READER_PROVIDER[reader]}
        for variant, dropped in [("same_family", own), ("common_exclusion", all_matches)]:
            kept = [j for j, s in enumerate(base) if s not in dropped]
            scores, _, _ = pairwise(sums[:, kept][:, :, [*range(len(metric_names)), len(metric_names)+i]],
                                    counts, metric_names, [reader], [base[j] for j in kept], reps, 0,
                                    shortlist_size=len(kept))
            row[variant] = {"excluded": sorted(dropped), "pairs": len(kept)*(len(kept)-1)//2,
                                "metrics": scores[reader]["metrics"]}
    return result


def mechanism(table_rows, metric_names, readers):
    results = {}
    a, b = np.triu_indices(10, k=1)
    for reader in readers:
        m = np.array([x["metrics"][:10] for x in table_rows])
        d = m[:, a] - m[:, b]
        q = np.array([x["qa"][reader][:10] for x in table_rows])
        y = q[:, a] - q[:, b]
        early = np.array([x["halves"][reader][0][:10] for x in table_rows])
        late = np.array([x["halves"][reader][1][:10] for x in table_rows])
        half_cos = (early[:, a] - early[:, b], late[:, a] - late[:, b])
        hm = np.isfinite(half_cos[0]) & np.isfinite(half_cos[1]) & (half_cos[0] != 0) & (half_cos[1] != 0)
        card = {"qa_nonties": int(np.count_nonzero(y)), "within": {}, "teds_bins": [],
                    "split_half_n": int(hm.sum()),
                    "split_half_agree": float(np.mean(np.sign(half_cos[0][hm]) == np.sign(half_cos[1][hm]))) if hm.any() else None}
        for i, name in enumerate(metric_names):
            sel = (np.abs(d[:, :, i]) > 1e-10) & (y != 0)
            card["within"][name] = {"decisive": int(sel.sum()),
                                        "agrees": int(np.sum(sel & (np.sign(d[:, :, i]) == np.sign(y))))}
        if "teds" in metric_names:
            k = metric_names.index("teds")
            z = d[:, :, k]
            good = np.minimum(m[:, a, k], m[:, b, k]) >= .8
            for lo, hi in zip((0, .01, .02, .05, .10), (.01, .02, .05, .10, .201), strict=True):
                g = good & (np.abs(z) >= lo) & (np.abs(z) < hi)
                selected = g & (np.abs(z) > 1e-10) & (y != 0)
                card["teds_bins"].append({"lo": lo, "hi": hi, "eligible": int(g.sum()),
                    "decisive": int(selected.sum()), "agrees": int(np.sum(selected & (np.sign(z) == np.sign(y))))})
            card["perfect_unit_offset"] = [
                {"n": int((q[:, i] == 1).sum()),
                     "offset": float(np.mean(1-m[q[:, i] == 1, i, k])) if (q[:, i] == 1).any() else None}
                for i in range(10)
            ]
        results[reader] = card
    return results


OHR_CONDITIONS = ("MinerU", "Qwen2.5-VL", "gt")


def external_page_counts(path):
    """Project an authorized local response ledger to anonymous paired score totals."""
    valid = {}
    for row in safe_lines(path):
        key = (tuple(row["page"]), row["condition"])
        if row.get("status") == 200 or row.get("skipped"):
            valid[key] = row
    cases = sorted({p for p, _ in valid if all((p, s) in valid for s in OHR_CONDITIONS)})
    if not cases:
        raise ValueError("No complete paired OHR pages")
    counts = []
    for p in cases:
        qs = valid[p, "gt"]["questions"]
        if not all(valid[p, s]["questions"] == qs for s in OHR_CONDITIONS):
            raise ValueError("OHR conditions do not share identical questions")
        counts.append([len(qs), *(int(scored(valid[p, s], qs).sum()) for s in OHR_CONDITIONS)])
    return {"columns": ["questions", *OHR_CONDITIONS], "counts": counts}


def external():
    path = RUN / "ohr-terra-counts.json"
    cached = json.loads(path.read_text(encoding="utf-8"))
    if cached["columns"] != ["questions", *OHR_CONDITIONS]:
        raise ValueError("Unexpected OHR score columns")
    if not cached["counts"] or any(
        len(row) != 4 or any(type(x) is not int for x in row) or row[0] < 1
        or any(not 0 <= x <= row[0] for x in row[1:]) for row in cached["counts"]
    ):
        raise ValueError("Invalid OHR paired score counts")
    values = np.array(cached["counts"], dtype=np.int64)
    size = values[:, 0]
    delta = values[:, 1] - values[:, 2]
    rng = np.random.default_rng(6947)
    boot = rng.multinomial(len(size), np.full(len(size), 1 / len(size)), size=2000)
    return {"ohr-terra": {
        "pages": len(size), "questions": int(size.sum()),
        "correct": dict(zip(OHR_CONDITIONS, values[:, 1:].sum(axis=0).tolist(), strict=True)),
        "mineru_minus_qwen": float(delta.sum() / size.sum()),
        "mineru_minus_qwen_ci": interval((boot @ delta) / (boot @ size)).tolist(),
    }}


def supplemental(question_pages, systems):
    results = {}
    for path in RUN.glob("reader-*-supplemental.jsonl"):
        reader = path.name.split("-")[1]
        primary = score_rows(safe_lines(RUN / f"reader-{reader}.jsonl"))
        rewritten = score_rows(safe_lines(path))
        totals = defaultdict(list)
        for row in question_pages:
            page = row["page"]
            qs = [q for q in row["questions"] if q["op"] != "lookup"]
            if not qs:
                continue
            for cond, base in [(f"html:{s}", s) for s in systems[:10]] + [
                    (s, "gold") for s in ("header_join", "span_loss", "span_repeat", "pipe")]:
                a, b = rewritten.get((page, cond)), primary.get((page, base))
                if a is None or b is None:
                    continue
                if not all(x.get("status") == 200 or x.get("skipped") for x in (a, b)):
                    continue
                cat = "normalised_native" if cond.startswith("html:") else cond
                totals[cat].append((page, int(scored(a, qs).sum()), int(scored(b, qs).sum()), len(qs)))
        for category, vals in totals.items():
            by_page = defaultdict(lambda: np.zeros(3))
            for page, new, base, n in vals:
                by_page[page] += [new, base, n]
            v = np.array(list(by_page.values()))
            t = v.sum(axis=0)
            rng = np.random.default_rng(6952)
            w = rng.multinomial(len(v), np.full(len(v), 1/len(v)), 2000)
            draws = w @ v
            results[f"{reader}:{category}"] = {"pages": len(v), "comparisons": len(vals), "total": int(t[2]),
                "correct_rewritten": int(t[0]), "correct_base": int(t[1]), "gap": float((t[0]-t[1])/t[2]),
                "gap_ci": interval((draws[:, 0]-draws[:, 1])/draws[:, 2]).tolist()}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readers", nargs="+", default=["terra", "claude"])
    p.add_argument("--pages", type=int, default=120)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--outer", type=int, default=250)
    p.add_argument("--fast-only", action="store_true")
    p.add_argument("--exclude-disputed", action="store_true")
    p.add_argument("--family-sensitivity", action="store_true")
    p.add_argument("--require-resolved", action="store_true", help="Stop prefix before any transport failure")
    p.add_argument("--name", default="summary")
    args = p.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    systems = manifest["qa"]
    question_pages = list(lines(RUN / "questions.jsonl"))[:args.pages]
    disputed = set()
    if args.exclude_disputed:
        screen = json.loads((RUN / "gold-consensus.json").read_text(encoding="utf-8"))
        disputed = {(x["page"], x["question_id"]) for x in screen["observations"]}
    logs = {r: score_rows(safe_lines(RUN / f"reader-{r}.jsonl")) for r in args.readers}
    mlog = {}
    offline_counts = {}
    for mode in (["fast"] if args.fast_only else ["fast", "teds"]):
        rows = {(x["page"], x["system"]): x for x in safe_lines(RUN / f"metrics-{mode}.jsonl") if "tables" in x}
        offline_counts[mode] = {"units": len(rows), "tables": sum(len(x["tables"]) for x in rows.values()),
                                    "pages": len({p for p, _ in rows}), "systems": len({s for _, s in rows})}
        mlog[mode] = {(p, s, t["table"]): t for (p, s), x in rows.items() for t in x["tables"]}
    metric_names = [m for m in METRICS if not args.fast_only or not (m.startswith("teds") or m == "grits_top")]
    table_rows, totals, counts, coverage = [], [], [], []
    control = defaultdict(Counter)
    execution = defaultdict(Counter)
    question_counts = Counter()
    excluded = 0
    for row in question_pages:
        page = row["page"]
        # Do not peek at outcomes to decide whether a full page is finished.
        needed = [(r, s) for r in args.readers for s in systems]
        if any((page, s) not in logs[r] or (args.require_resolved and
               logs[r][page, s].get("status") != 200 and not logs[r][page, s].get("skipped"))
               for r, s in needed):
            break
        by_table = defaultdict(list)
        for q in row["questions"]:
            if q["op"] != "lookup":
                if (page, q["id"]) in disputed:
                    excluded += 1
                else:
                    by_table[q["table"]].append(q)
        c = []
        for table, qs in by_table.items():
            merged = [{k: v for mode in mlog.values() for k, v in mode.get((page, s, table), {}).items()}
                      for s in systems]
            if not all(all(k in x for k in metric_names) for x in merged):
                continue
            estimates = {r: np.array([scored(logs[r][page, s], qs) for s in systems]) for r in args.readers}
            qa = {r: v.mean(axis=1) for r, v in estimates.items()}
            halves = {r: (v[:, ::2].mean(axis=1), v[:, 1::2].mean(axis=1) if len(qs) > 1 else np.full(len(systems), np.nan))
                      for r, v in estimates.items()}
            m = [[x[k] for k in metric_names] for x in merged]
            c.append(np.column_stack([np.array(m), *qa.values()]))
            table_rows.append({"page": page, "table": table, "questions": len(qs), "metrics": m, "qa": qa, "halves": halves,
                                   "cells": merged[0].get("cells")})
            for q in qs:
                question_counts[q["op"]] += 1
            for r in args.readers:
                control[r].update({"native_correct": int(estimates[r].sum()), "native_n": len(qs)*len(systems)})
                for cond in ("gold", "none"):
                    if (page, cond) in logs[r]:
                        control[r].update({f"{cond}_correct": int(scored(logs[r][page, cond], qs).sum()),
                                           f"{cond}_n": len(qs)})
        if not c:
            continue
        for r, s in needed:
            log = logs[r][page, s]
            kind = ("skipped" if log.get("skipped") else "transport_failure" if log.get("status") != 200
                    else "format_failure" if log.get("answers") is None else "decoded")
            execution[r][kind] += 1
            for key, value in log.get("usage", {}).items():
                execution[r][key] += value
            for err in log.get("errors", []):
                execution[r][err] += 1
        coverage.append({"page": page, "eligible_tables": len(by_table), "measured_tables": len(c)})
        totals.append(np.sum(c, axis=0))
        counts.append(len(c))
    if len(totals) < 5:
        raise RuntimeError(f"Only {len(totals)} complete common pages")
    stat, pairs, mu = pairwise(np.array(totals), np.array(counts), metric_names, args.readers,
                               systems, args.reps, args.outer)
    reader_info = {r: sorted({(row["deployment"], row.get("response_model") or "")
                              for row in logs[r].values() if row.get("status") == 200}) for r in args.readers}
    output = {"pages": len(totals), "tables": sum(counts), "systems": systems, "question_counts": question_counts,
                  "large_tables": sum((t["cells"] or 0) > 300 for t in table_rows),
                  "reader_models": reader_info, "execution": execution, "controls": control, "results": stat,
                  "metrics": {m: dict(zip(systems, mu[:, i].tolist(), strict=True)) for i, m in enumerate(metric_names)},
                  "mechanism": mechanism(table_rows, metric_names, args.readers),
                  "matched_page_coverage": coverage, "offline_counts": offline_counts, "external": external(),
                  "supplemental": supplemental(question_pages, systems),
                  "consensus_flagged_questions_excluded": excluded,
                  "bootstrap": {"reps": args.reps, "outer": args.outer, "inner": 199, "margin": MARGIN, "seed": 12497}}
    if args.family_sensitivity:
        output["family_sensitivity"] = family_sensitivity(
            np.array(totals), np.array(counts), metric_names, args.readers, systems, args.reps)
    (RUN / f"{args.name}.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    (RUN / f"{args.name}-pairs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pairs), encoding="utf-8")
    print(f"{output['pages']} pages, {output['tables']} tables; {sum(question_counts.values())} main questions", flush=True)


if __name__ == "__main__":
    main()
