"""Summarize offline metric coverage without conflating it with reader coverage."""
import json
from collections import Counter, defaultdict

from .analyse import safe_lines
from .download import DATA, lines
from .questions import RUN


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    n_pages = sum(1 for _ in lines(DATA / "gold.jsonl"))
    payload = {"source_pages": n_pages, "modes": {}}
    for mode in ("fast", "teds"):
        last_success = {}
        attempts_failed = Counter()
        for x in safe_lines(RUN / f"metrics-{mode}.jsonl"):
            key = x["page"], x["system"]
            if "tables" in x:
                last_success[key] = x["tables"]
            elif "error" in x:
                attempts_failed[key] += 1
        parser_rollup = {}
        for meta in manifest["offline"]:
            parser = meta["pipeline"]
            rows = [t for (_, s), t in last_success.items() if s == parser]
            if not rows:
                continue
            per_metric = defaultdict(list)
            for page in rows:
                for table in page:
                    for k, val in table.items():
                        if k not in ("table", "pred_table", "canonical_available", "cells") and val is not None:
                            per_metric[k].append(val)
            parser_rollup[parser] = {
                "pages": len(rows), "tables": sum(map(len, rows)),
                "means": {k: sum(v) / len(v) for k, v in per_metric.items()},
                "unresolved_errors": sum(s == parser and (p, s) not in last_success for p, s in attempts_failed),
            }
        payload["modes"][mode] = {"scored_page_parser_units": len(last_success),
                                  "failed_attempts_including_resolved": sum(attempts_failed.values()),
                                  "systems": parser_rollup}
    path = RUN / "offline-coverage.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for mode, vals in payload["modes"].items():
        coverage = Counter(s["pages"] for s in vals["systems"].values())
        print(f"{mode}: {vals['scored_page_parser_units']} page-parser units; parser page coverage {dict(coverage)}")


if __name__ == "__main__":
    main()
