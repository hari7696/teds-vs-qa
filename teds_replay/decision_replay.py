"""Document-held-out parser decisions and question-level direction agreement from cached runs."""
import argparse
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from parse_bench.evaluation.metrics.parse.table_extraction import extract_table_pairs

from .analyse import correct, safe_lines, score_rows
from .download import DATA, lines
from .questions import RUN, expand, tables
from .reader import load_outputs

READERS = ("terra", "claude")
POLICIES = ("teds", "gtrm", "next_page", "bind", "cal_qa", "incumbent", "hindsight")
OPS = ("sum", "difference", "larger", "ratio", "positive")
REPS = 4000
SEED = 318334
CASE_PAGE = "table/FBLB-134215544_page98"
CASE_ID = "17"
CASE_SYSTEMS = ("google_gemini_3_flash_thinking_high_parse_with_layout_file", "pulse_ultra_2")
INPUTS = (DATA / "gold.jsonl", DATA / "manifest.json", *(RUN / name for name in (
    "questions.jsonl", "terra-claude-120.json", "metrics-teds.jsonl", "metrics-fast.jsonl",
    "reader-terra.jsonl", "reader-claude.jsonl", "case-evidence.json")))


def input_digests():
    return {p.relative_to(RUN.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}


def source_stem(row):
    match = re.fullmatch(r"docs/table/(.+)_page([0-9]+)\.pdf", row["pdf"].replace("\\", "/"))
    if match is None or row["id"] != f"{match[1]}_page{match[2]}_expected_markdown":
        raise ValueError("Release path and source-page ID are inconsistent")
    return unicodedata.normalize("NFC", match[1]).casefold()


def winner(x):
    """Use shortlist order to break exact/numerical ties."""
    return np.argmax(x >= x.max(axis=-1, keepdims=True) - 1e-12, axis=-1)


def choices(metric, qa, weights):
    """Each held-out document is removed in full, even if drawn repeatedly."""
    train_m = np.einsum("bd,dmp->bmp", weights, metric)[:, None] - weights[:, :, None, None] * metric
    train_q = np.einsum("bd,drp->brp", weights, qa)[:, None] - weights[:, :, None, None] * qa
    chosen_m, chosen_q = winner(train_m), winner(train_q)
    own_best = winner(qa)
    b, d, r = chosen_q.shape
    m = len(POLICIES) - 3
    selection = np.broadcast_to(chosen_m[:, :, None], (b, d, r, m))
    return np.concatenate((selection, chosen_q[..., None], np.zeros_like(chosen_q[..., None]),
                           np.broadcast_to(own_best[None, ..., None], (b, d, r, 1))), axis=-1)


def evaluate(metric, qa, counts, weights):
    pick = choices(metric, qa, weights)
    doc = np.arange(len(qa))[None, :, None, None]
    reader = np.arange(qa.shape[1])[None, None, :, None]
    held = qa[doc, reader, pick]
    pooled = (weights[:, :, None, None] * held).sum(axis=1) / (weights @ counts)[:, None, None]
    return pooled, pick, held


def ci(draws):
    return np.quantile(draws, (.025, .975), axis=0).tolist()


def agreement_counts(qa_delta, teds, gtrm):
    non_tied = qa_delta != 0
    t, g = non_tied & (teds != 0), non_tied & (gtrm != 0)
    common = t & g
    return [non_tied.sum(), t.sum(), g.sum(), ((teds == qa_delta) & t).sum(), ((gtrm == qa_delta) & g).sum(),
            common.sum(), ((teds == qa_delta) & common).sum(), ((gtrm == qa_delta) & common).sum()]


def case_evidence(shortlist, data, *, verify_source=False):
    """Check the published illustration against the cache, optionally the upstream parses."""
    _, _, t, qs, scores, _ = next(x for x in data if x[0] == CASE_PAGE and any(q["id"] == CASE_ID for q in x[3]))
    q = next(q for q in qs if q["id"] == CASE_ID)
    expected = [(entry[3], entry[4]) for entry in q["inputs"]]
    named_rows = {r for r, _ in expected}
    gold = next(x["gold"] for x in lines(RUN / "questions.jsonl") if x["page"] == CASE_PAGE)
    indices = {entry["system"]: next(x["pred_table"] for x in entry["tables"] if x["table"] == t)
               for entry in lines(RUN / "metrics-fast.jsonl")
               if entry["page"] == CASE_PAGE and entry["system"] in CASE_SYSTEMS and "tables" in entry}
    parsers = {}
    saved = json.loads((RUN / "case-evidence.json").read_text(encoding="utf-8"))
    outputs = load_outputs(CASE_SYSTEMS) if verify_source else None
    for s in CASE_SYSTEMS:
        index = indices[s]
        assert index is not None
        if outputs is None:
            columns = saved["parsers"][s]["columns"]
        else:
            _, candidates, _ = extract_table_pairs(gold, outputs[s][CASE_PAGE])
            table, = tables(candidates[index].raw_html)
            grid, header = expand(table)
            columns = []
            for name in ("Peril 4", "Peril 5"):
                col, = [j for j, label in enumerate(grid[header[-1]]) if label == name]
                headers = [grid[i][col] for i in header]
                values = [[row[0], row[col]] for i, row in enumerate(grid) if i not in header and row[0] in named_rows]
                columns.append({"headers": headers, "operands": values})
        assert sorted(tuple(x) for x in columns[0]["operands"]) == sorted(expected), s
        answers = {}
        for r in READERS:
            log = score_rows(safe_lines(RUN / f"reader-{r}.jsonl"))[CASE_PAGE, s]
            assert log["status"] == 200 and CASE_ID in log["answers"]
            answers[r] = log["answers"][CASE_ID]
        parsers[s] = {"table_index": index, "columns": columns, "answers": answers,
                      "teds": float(scores[0, shortlist.index(s)]), "gtrm": float(scores[1, shortlist.index(s)])}
    result = {"page": CASE_PAGE, "question_id": CASE_ID, "gold_table_index": t, "question": q["question"],
              "expected": q["answer"], "expected_operands": [list(x) for x in expected], "parsers": parsers}
    if result != saved:
        raise ValueError("The reported case does not match the cached scores or fetched source")
    return result


def records():
    snapshot = json.loads((RUN / "terra-claude-120.json").read_text(encoding="utf-8"))
    shortlist = snapshot["systems"][:10]
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if shortlist != manifest["qa"][:10] or len(set(shortlist)) != 10:
        raise ValueError("The frozen reader and release shortlists differ")
    gold = {f"table/{r['pdf'].rsplit('/', 1)[-1].removesuffix('.pdf')}": r for r in lines(DATA / "gold.jsonl")}
    question_pages = {r["page"]: r for r in lines(RUN / "questions.jsonl")}
    logs = {r: score_rows(safe_lines(RUN / f"reader-{r}.jsonl")) for r in READERS}
    metrics = {}
    for kind in ("fast", "teds"):
        for entry in lines(RUN / f"metrics-{kind}.jsonl"):
            if entry["system"] not in shortlist:
                continue
            for t in entry.get("tables", []):
                metrics.setdefault((entry["page"], t["table"], entry["system"]), {}).update(t)
    result = []
    page_groups = {}
    for page_entry in snapshot["matched_page_coverage"]:
        p = page_entry["page"]
        group = source_stem(gold[p])
        page_groups[p] = group
        tables = defaultdict(list)
        for q in question_pages[p]["questions"]:
            if q["op"] != "lookup":
                tables[q["table"]].append(q)
        assert len(tables) == page_entry["measured_tables"]
        for t, qs in sorted(tables.items()):
            scores = np.array([[metrics[p, t, s][m] for s in shortlist] for m in POLICIES[:-3]])
            answers = np.empty((len(READERS), len(qs), len(shortlist)), dtype=int)
            for i, reader in enumerate(READERS):
                for k, system in enumerate(shortlist):
                    entry = logs[reader][p, system]
                    assert entry.get("status") == 200 or entry.get("skipped"), (p, system)
                    values = entry.get("answers") or {}
                    answers[i, :, k] = [correct(values.get(q["id"]), q) for q in qs]
            result.append((p, group, t, qs, scores, answers))
    assert len(result) == snapshot["tables"]
    assert sum(len(x[3]) for x in result) == sum(snapshot["question_counts"].values())
    return shortlist, page_groups, result


def run(*, verify_case=False):
    shortlist, page_groups, data = records()
    docs = sorted(set(page_groups.values()))
    by_doc = {g: i for i, g in enumerate(docs)}
    n = len(docs)
    metric = np.zeros((n, len(POLICIES)-3, len(shortlist)))
    qa = np.zeros((n, len(READERS), len(shortlist)))
    sizes = np.zeros(n, dtype=int)
    question_counts = Counter()
    operation = np.zeros((n, len(OPS), len(READERS), 8), dtype=int)
    pairs = np.array(list(itertools.combinations(range(len(shortlist)), 2)))
    a, b = pairs.T
    for _, group, _, qs, scores, answers in data:
        d = by_doc[group]
        metric[d] += scores
        qa[d] += answers.mean(axis=1)
        sizes[d] += 1
        teds, gtrm = (np.sign(np.where(np.abs(values[a] - values[b]) > 1e-12, values[a] - values[b], 0))
                      for values in scores[:2])
        for j, q in enumerate(qs):
            op = q["op"]
            question_counts[op] += 1
            for i, y in enumerate(answers[:, j, a] - answers[:, j, b]):
                operation[d, OPS.index(op), i] += agreement_counts(y, teds, gtrm)
    weights = np.random.default_rng(SEED).multinomial(n, np.repeat(1/n, n), size=REPS)
    # A draw with just one unique document cannot calibrate that document.
    weights = weights[(weights > 0).sum(axis=1) > 1]
    point, picks, held = evaluate(metric, qa, sizes, np.ones((1, n), dtype=int))
    boot, _, _ = evaluate(metric, qa, sizes, weights)
    k, h = POLICIES.index("cal_qa"), POLICIES.index("hindsight")
    choice_results = {}
    for r, reader in enumerate(READERS):
        choice_results[reader] = {}
        for j, policy in enumerate(POLICIES):
            hist = Counter(shortlist[i] for i in picks[0, :, r, j])
            most = max(hist, key=lambda s: (hist[s], -shortlist.index(s)))
            choice_results[reader][policy] = {
                "qa": point[0, r, j], "correct_table_equivalents": held[0, :, r, j].sum(),
                "versus_cal_qa": point[0, r, j]-point[0, r, k],
                "versus_cal_qa_ci": ci(boot[:, r, j]-boot[:, r, k]),
                "regret": point[0, r, h]-point[0, r, j], "regret_ci": ci(boot[:, r, h]-boot[:, r, j]),
                "equal_document_qa": float(np.mean(held[0, :, r, j]/sizes)),
                "most_picked": most, "most_picked_folds": hist[most], "selection_histogram": dict(hist),
            }
    folds = []
    for d, group in enumerate(docs):
        test_pages = [p for p, g in page_groups.items() if g == group]
        folds.append({"document": group, "test_pages": test_pages, "test_tables": int(sizes[d]),
                      "calibration_tables": int(sizes.sum()-sizes[d]),
                      "choices": {reader: dict(zip(POLICIES, (shortlist[j] for j in picks[0, d, i]), strict=True))
                                  for i, reader in enumerate(READERS)}})
    observed = operation.sum(axis=0)
    sampled = np.einsum("bd,dork->bork", weights, operation)
    stratified = {}
    for i, op in enumerate(OPS):
        stratified[op] = {}
        for j, reader in enumerate(READERS):
            non, tn, gn, ta, ga, common, tc, gc = observed[i, j]
            bs = sampled[:, i, j]
            valid = bs[:, 5] > 0
            stratified[op][reader] = {
                "questions": question_counts[op], "non_tied_qa_pairs": int(non),
                "teds_own": [int(ta), int(tn)], "gtrm_own": [int(ga), int(gn)],
                "common_pairs": int(common), "teds_agrees": int(tc), "gtrm_agrees": int(gc),
                "active_documents": int((operation[:, i, j, 5] > 0).sum()),
                "gtrm_minus_teds": (gc-tc)/common if common else None,
                "gtrm_minus_teds_ci": ci((bs[valid, 7]-bs[valid, 6])/bs[valid, 5]) if common else None,
            }
    return {
        "regime": "leave-one-released-source-stem-out", "selection": choice_results, "folds": folds,
        "pages": len(page_groups), "tables": int(sizes.sum()), "questions": sum(question_counts.values()),
        "documents": n, "largest_group_pages": max(Counter(page_groups.values()).values()),
        "largest_group_tables": int(sizes.max()), "calibration_tables_range": [
            int(sizes.sum()-sizes.max()), int(sizes.sum()-sizes.min())],
        "effective_table_weight_documents": float(sizes.sum()**2 / np.square(sizes).sum()),
        "shortlist": shortlist, "operations": stratified, "bootstrap": {"seed": SEED, "draws": len(weights)},
        "audited_example": case_evidence(shortlist, data, verify_source=verify_case),
        "input_sha256": input_digests(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and require identical saved results")
    parser.add_argument("--verify-case-source", action="store_true", help="Also realign the two fetched parser outputs")
    args = parser.parse_args()
    output = run(verify_case=args.verify_case_source)
    path = RUN / "decision-replay.json"
    rendered = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if args.check:
        if path.read_text(encoding="utf-8") != rendered:
            raise ValueError(f"{path.name} differs from the cached replay")
    else:
        path.write_text(rendered, encoding="utf-8")
    print(f"{output['pages']} pages, {output['documents']} document groups, "
          f"{output['tables']} held-out table scores per reader and policy.")


if __name__ == "__main__":
    main()
