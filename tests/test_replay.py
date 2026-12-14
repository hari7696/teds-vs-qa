"""Offline regression tests; never contacts a model endpoint."""
import json
import os
import unittest

import numpy as np

from teds_replay.analyse import classify, correct, pairwise
from teds_replay.download import DATA, lines
from teds_replay.metrics import offline_baselines, score, teds
from teds_replay.questions import RUN, expand, number, table_questions, tables
from teds_replay.reader import parse_answer, replace_tables

FIXTURE = """<table>
<tr><th rowspan="2">Row</th><th colspan="2">Year</th></tr>
<tr><th>2024</th><th>2025</th></tr>
<tr><td>North</td><td>2</td><td>15</td></tr>
<tr><td>South</td><td>-3</td><td>20</td></tr>
<tr><td>West</td><td>-9</td><td>25</td></tr>
</table>"""


class ReplayTests(unittest.TestCase):
    def test_numeric_scoring(self):
        self.assertEqual(number("(£1,500.5)"), (-1500.5, "£"))
        self.assertIsNone(number("3,14"))
        self.assertTrue(correct("1.001", {"answer": "1"}))
        self.assertFalse(correct("1.003", {"answer": "1"}))
        self.assertTrue(correct("1e-10", {"answer": "1E-10", "op": "ratio"}))
        self.assertFalse(correct("28%", {"answer": "28", "op": "ratio"}))
        self.assertTrue(correct("North", {"answer": "north", "textual": True}))
        self.assertFalse(correct(None, {"answer": "0"}))

    def test_question_evidence_and_rewrites(self):
        table = tables(FIXTURE)[0]
        grid, header = expand(table)
        self.assertEqual(header, [0, 1])
        self.assertEqual(grid[0], ["Row", "Year", "Year"])
        self.assertEqual(grid[1], ["Row", "2024", "2025"])
        qs = table_questions(table, "seed")
        self.assertEqual(qs, table_questions(table, "seed"))
        self.assertTrue(all(len(q["inputs"]) >= 2 for q in qs if q["op"] != "lookup"))
        for q in qs:
            for c, _, r, _, supplied_value in q["inputs"]:
                self.assertEqual(supplied_value, grid[r][c])
        self.assertIn("Year/2025", replace_tables(FIXTURE, "header_join"))
        self.assertNotEqual(replace_tables(FIXTURE, "span_repeat"), replace_tables(FIXTURE, "span_loss"))
        self.assertIn("| --- |", replace_tables(FIXTURE, "pipe"))
        self.assertEqual(offline_baselines(FIXTURE, FIXTURE), (1, 1))

    def test_json_decode(self):
        self.assertEqual(parse_answer('```json\n{"1": 2}\n```'), {"1": 2})
        self.assertEqual(parse_answer('Answer:\n{"1": 2}\nDone.'), {"1": 2})
        self.assertIsNone(parse_answer('First {"1": 2}; second {"1": 3}'))
        self.assertIsNone(parse_answer("summary: 2"))
        self.assertIsNone(parse_answer("[]"))

    def test_equivalence_and_significance_can_overlap(self):
        m = np.array([[.001, .02, -.04, -.02], [.02, .04, -.01, .01]])
        qa = np.array([[.001, -.06, -.03, .02], [.01, -.04, .03, .05]])
        self.assertEqual(classify(m, qa), {
            "metric_significant": 3, "qa_significant": 3, "qa_equivalent": 1,
            "equivalent_significant": 1, "missed": 1, "reversed": 1, "directional": 1, "unresolved": 1,
        })

    def test_bootstrap_pair_count(self):
        data = np.arange(10) / 10
        constant = np.tile(np.column_stack([data, data]), (7, 1, 1))
        names = [str(x) for x in range(10)]
        result, pairs, _ = pairwise(constant, np.ones(7), ["teds"], ["reader"], names, 100, 0)
        card = result["reader"]["metrics"]["teds"]
        self.assertEqual(len(pairs), 45)
        self.assertEqual(card["directional"], 45)
        self.assertEqual(card["regret"], 0)

    def test_teds_acceleration_parity(self):
        if not (DATA / "pubtabnet" / "metric.py").exists():
            self.skipTest("Run python -m teds_replay.download to fetch the reference implementation")
        original = os.environ.get("REPLAY_REFERENCE_APTED")
        try:
            for target in (FIXTURE.replace("North", "N"), FIXTURE.replace('colspan="2"', 'colspan="1"'),
                           FIXTURE.replace("<td>15</td>", ""), FIXTURE):
                for structural in (False, True):
                    os.environ["REPLAY_REFERENCE_APTED"] = "1"
                    ref = teds(FIXTURE, target, structural)
                    os.environ["REPLAY_REFERENCE_APTED"] = "0"
                    self.assertAlmostEqual(teds(FIXTURE, target, structural), ref, places=12)
        finally:
            if original is None:
                os.environ.pop("REPLAY_REFERENCE_APTED", None)
            else:
                os.environ["REPLAY_REFERENCE_APTED"] = original

    def test_fresh_cpu_kernels_include_grits_top(self):
        job = ("fixture", "parser", FIXTURE, FIXTURE, {})
        fast, slow = (score((*job, mode))["tables"][0] for mode in ("fast", "teds"))
        self.assertEqual(fast["gtrm"], 1.0)
        self.assertEqual(slow["teds"], 1.0)
        self.assertEqual(slow["grits_top"], 1.0)

    def test_input_manifest_and_questions(self):
        if not (RUN / "questions.jsonl").exists():
            self.skipTest("Prepare data first")
        m = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m["qa"]), len(set(m["qa"])))
        rows = list(lines(RUN / "questions.jsonl"))
        self.assertEqual(len(rows), len({r["page"] for r in rows}))
        for r in rows:
            self.assertTrue(any(q["op"] != "lookup" for q in r["questions"]))
            self.assertEqual(len(r["questions"]), len({q["id"] for q in r["questions"]}))


if __name__ == "__main__":
    unittest.main()
