"""Verify pinned inputs, question operands, metric alignment and reported counts."""
import argparse
import json
from collections import Counter
from pathlib import Path

from parse_bench.evaluation.metrics.parse.table_extraction import extract_normalized_tables

from .analyse import safe_lines
from .download import DATA, ROOT, lines, sha256
from .questions import RUN, execute, expand, number, tables


def page_id(record):
    return "table/" + record["pdf"].replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".pdf")


def signature(tab):
    return [c for line in expand(tab)[0] for c in line if c]


def artifact_name(path):
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else path.name


def verify(summary_path, output_path, *, all_inputs=False):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    source_count = 0
    for name, digest in manifest["sha256"].items():
        if name.startswith("results/") and not all_inputs:
            continue
        if sha256(DATA / name) != digest:
            raise ValueError(f"Source digest changed for {name}")
        source_count += 1
    gold = {page_id(x): x["expected_markdown"] for x in lines(DATA / "gold.jsonl")}
    gold_sizes = [len(tables(raw)) for raw in gold.values()]
    question_pages = list(lines(RUN / "questions.jsonl"))
    verified, aligned, total = 0, 0, 0
    mismatches = []
    for row in question_pages:
        expected = gold[row["page"]]
        assert row["gold"] == expected
        raw = tables(expected)
        official, _ = extract_normalized_tables(expected, side="expected")
        if len(raw) != len(official) or any(
            not tables(official[i].raw_html) or signature(raw[i]) != signature(tables(official[i].raw_html)[0])
            for i in range(min(len(raw), len(official)))
        ):
            mismatches.append(row["page"])
        else:
            aligned += 1
        for q in row["questions"]:
            inputs = q["inputs"]
            grid, _ = expand(raw[q["table"]])
            values = []
            for c, _, r, _, value in inputs:
                assert grid[r][c] == value
                values.append(number(value)[0])
            op = q["op"]
            if op == "lookup":
                target = str(values[0])
            elif op == "positive":
                target = str(sum(x > 0 for x in values))
            else:
                first, second = inputs
                labels = [first[3], second[3]] if first[0] == second[0] else [first[1], second[1]]
                target = execute(op, *values, *labels)
            assert target == q["answer"], (row["page"], q["id"])
            verified += 1
            total += op != "lookup"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    measured = {x["page"] for x in summary["matched_page_coverage"]}
    if unexpected := sorted(measured & set(mismatches)):
        raise ValueError(f"Metric and QA gold table indices disagree on {unexpected}")
    assert len(measured) == summary["pages"]
    assert sum(x["measured_tables"] for x in summary["matched_page_coverage"]) == summary["tables"]
    pairfile = summary_path.with_name(summary_path.stem + "-pairs.jsonl")
    pair_num = sum(1 for _ in lines(pairfile))
    assert pair_num == 45 * len(summary["results"]) * len(summary["metrics"])
    ledger = {}
    for path in RUN.glob("reader-*.jsonl"):
        rows = list(safe_lines(path))
        keys = {(r["page"], r["condition"]) for r in rows}
        retry = Counter(err for r in rows for err in r.get("errors", []))
        tokens = Counter()
        for row in rows:
            tokens.update(row.get("usage", {}))
        ledger[path.name] = {
            "recorded_jobs": len(rows), "unique_jobs": len(keys),
            "decoded": sum(r.get("answers") is not None and not r.get("skipped") for r in rows),
            "format_failure_first_or_retry": sum(r.get("status") == 200 and r.get("answers") is None for r in rows),
            "transport_failure": sum(not r.get("status") and not r.get("skipped") for r in rows),
            "transient_codes": retry,
            "reported_usage": tokens,
        }
    paths = [
        summary_path, pairfile, RUN / "questions.jsonl", ROOT / "pyproject.toml", ROOT / "uv.lock",
        RUN / "offline-coverage.json", ROOT / "reproduce.py",
        *sorted(Path(__file__).resolve().parent.glob("*.py")), *sorted((ROOT / "tests").glob("*.py")),
    ]
    output = {
        "input_files_verified": source_count, "source_pages": len(gold), "source_tables": sum(gold_sizes),
        "eligible_pages": len(question_pages), "eligible_questions": verified,
        "eligible_non_lookup_questions": total, "source_page_index_alignment": aligned,
        "nonmatching_unmeasured_pages": mismatches, "pair_rows": pair_num,
        "readers": ledger, "sha256": {artifact_name(p): sha256(p) for p in paths},
    }
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Verified {len(gold)} source pages, {sum(gold_sizes)} tables, {verified} question programs, {pair_num} pair rows.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("--output", type=Path, required=True, help="Explicit verification output path")
    p.add_argument("--all-inputs", action="store_true", help="Also require and verify all 20 fetched parser files")
    args = p.parse_args()
    verify(args.summary, args.output, all_inputs=args.all_inputs)
