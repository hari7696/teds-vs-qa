import unittest

import numpy as np

from teds_replay.analyse import family_sensitivity
from teds_replay.extension_analysis import boot_rate, check_baseline, effective_blocks, judge_value
from teds_replay.extension_runs import batches, judge_jobs, pack, perturb_jobs, perturb_tables

FIXTURE = """<table><thead><tr><th rowspan="2">Group</th><th colspan="2">Period</th></tr>
<tr><th>Jan</th><th>Feb</th></tr></thead><tbody><tr><td>A</td><td>4</td><td>3</td></tr>
<tr><td>B</td><td>2</td><td>5</td></tr></tbody></table>"""
QUESTION = {"table": 0, "id": "1", "op": "sum", "question": "Sum A and B in Jan?", "answer": "6"}


class ExtensionTest(unittest.TestCase):
    def test_frozen_baseline(self):
        self.assertEqual(len(check_baseline()), 6)

    def test_pair_packing(self):
        rows = [{"page": page, "gold": FIXTURE, "questions": [QUESTION]} for page in ("x", "y", "z")]
        data, eligible = perturb_tables(rows, 2)
        self.assertEqual(eligible["header_join_eligible"], 3)
        self.assertEqual(len(data["pipe"]), 2)
        self.assertIn("Period/Jan", data["header_join"][0][2])
        self.assertIn("<th></th>", data["span_loss"][0][2])
        self.assertNotIn("colspan", data["span_repeat"][0][2])
        self.assertIn("| --- |", data["pipe"][0][2])
        treatment = list(batches(perturb_jobs(data["header_join"], False), 2))
        gold = list(batches(perturb_jobs(data["header_join"], True), 2))
        self.assertEqual(len(treatment), len(gold))
        a, t = pack(treatment[0], "perturb")
        b, g = pack(gold[0], "perturb")
        self.assertEqual(a, b)
        self.assertEqual(list(a), ["1", "2"])
        self.assertNotIn("6", t)
        self.assertIn('colspan="2"', g)

    def test_judge_blindness_and_missing(self):
        groups = list(batches(judge_jobs([({"system": "purple", "page": "x"}, "gold1", "pred1"),
                                         ({"system": "yellow", "page": "y"}, "gold2", "")]), 3))
        valid = next(g for g in groups if not g[0][2])
        refs, text = pack(valid, "judge")
        self.assertEqual(refs["1"]["system"], "purple")
        self.assertNotIn("purple", text)
        self.assertNotIn("yellow", text)
        self.assertTrue(any(g[0][2] == "unmatched" for g in groups))
        self.assertEqual(judge_value("8"), 0.8)
        self.assertIsNone(judge_value(8.2))
        self.assertIsNone(judge_value(True))
        self.assertIsNone(judge_value("11"))

    def test_family_pair_counts(self):
        labels = ["openai_astra", "anthropic_opus", *map(str, range(8))]
        values = np.random.default_rng(1).uniform(size=(6, 10, 4))
        result = family_sensitivity(values, np.ones(6), ["teds"], ["terra", "claude", "flash"],
                                    labels, 40)
        self.assertEqual(result["terra"]["same_family"]["pairs"], 36)
        self.assertEqual(result["claude"]["common_exclusion"]["pairs"], 28)
        self.assertEqual(result["flash"]["same_family"]["pairs"], 45)

    def test_bootstrap_ratio_is_paired_and_handles_no_denominator(self):
        self.assertEqual(boot_rate([(0, 0)]), (None, None))
        rate, ci = boot_rate([(2, 4), (1, 2), (3, 6)])
        self.assertEqual(rate, 0.5)
        self.assertEqual(ci, [0.5, 0.5])

    def test_only_complete_output_repair_pairs_replace_the_originals(self):
        gold = {"id": "gold", "condition": "gold:pipe", "items": {"1": {}}, "status": 200, "answers": {"1": 6}}
        rewrite = dict(gold, id="rewrite", condition="pipe", answers=None)
        gg = dict(gold, id="g2", supersedes="gold", repair_pair="paired", answers={"1": 7})
        rr = dict(rewrite, id="r2", supersedes="rewrite", repair_pair="paired", answers={"1": 6})
        self.assertEqual(effective_blocks([gold, rewrite, gg]), {"gold": gold, "rewrite": rewrite})
        self.assertEqual(effective_blocks([gold, rewrite, gg, rr]), {"gold": gg, "rewrite": rr})


if __name__ == "__main__":
    unittest.main()
