"""Regression checks for release-specific projections and published-only evidence."""
import json
import unittest

from teds_replay.analyse import external, external_page_counts
from teds_replay.download import ROOT
from teds_replay.questions import RUN
from teds_replay.sanitize_cache import projection


class ReleaseTest(unittest.TestCase):
    def test_projection_preserves_failed_success_and_repair_semantics(self):
        row = {"id": "r", "condition": "gold:pipe", "status": 200, "answers": None,
               "repair_pair": "p", "supersedes": "old", "errors": ["429:RateLimitReached"],
               "items": {"1": {"question": "3"}}, "rate_headers": {"Retry-After": "5"}, "start": "local"}
        self.assertEqual(projection(row, "extension"), {
            key: val for key, val in row.items() if key not in {"rate_headers", "start"}
        })
        with self.assertRaises(ValueError):
            projection(dict(row, endpoint="http://example.invalid"), "extension")
        with self.assertRaises(ValueError):
            projection(dict(row, answers={"1": "https://example.invalid"}), "extension")

    def test_ohr_page_counts_retain_exact_paired_results(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=ROOT) as tmp:
            path = ROOT / tmp / "fixture.jsonl"
            questions = [{"id": "1", "answer": "3", "question": "not retained"}]
            sample = [
                {"page": ["not retained", 1], "status": 200, "condition": condition,
                 "questions": questions, "answers": {"1": answer}}
                for condition, answer in (("MinerU", 3), ("Qwen2.5-VL", 2), ("gt", 3))
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in sample), encoding="utf-8")
            self.assertEqual(external_page_counts(path)["counts"], [[1, 1, 0, 1]])
        primary = json.loads((RUN / "terra-claude-120.json").read_text(encoding="utf-8"))
        self.assertEqual(external(), primary["external"])

    def test_author_evidence_is_aggregate_only(self):
        aggregate = json.loads((ROOT / "audit/aggregate.json").read_text(encoding="utf-8"))
        self.assertEqual(aggregate["count"], sum(aggregate["counts"].values()))
        counts, gate = aggregate["counts"], aggregate["gate"]
        self.assertEqual(gate["confirmed"], counts["error"])
        self.assertEqual(gate["worst_case"], aggregate["count"] - counts["valid"])
        main = json.loads((RUN / "terra-claude-120.json").read_text(encoding="utf-8"))
        for name, removed in (("confirmed", 1), ("worst-case", 3)):
            candidate = json.loads((RUN / f"author-{name}-120.json").read_text(encoding="utf-8"))
            self.assertEqual(candidate["author_audit_exclusion"]["removed_questions"], removed)
            for reader in ("terra", "claude"):
                teds = main["results"][reader]["metrics"]["teds"]
                sensitivity = candidate["results"][reader]["metrics"]["teds"]
                for key in ("metric_significant", "equivalent_significant", "unresolved", "missed", "reversed"):
                    self.assertEqual(teds[key], sensitivity[key])
