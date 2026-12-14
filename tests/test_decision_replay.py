import unittest

import numpy as np

from teds_replay.decision_replay import POLICIES, agreement_counts, choices, evaluate, source_stem, winner


class DecisionReplayTest(unittest.TestCase):
    def test_public_stem_keeps_pages_together_and_verifies_ids(self):
        def row(stem, page):
            return {"pdf": f"docs/table/{stem}_page{page}.pdf", "id": f"{stem}_page{page}_expected_markdown"}

        self.assertEqual(source_stem(row("Cafe\u0301_filing", 2)), source_stem(row("CAFÉ_filing", 17)))
        self.assertNotEqual(source_stem(row("filing_page5", 2)), source_stem(row("filing", 5)))
        with self.assertRaises(ValueError):
            source_stem(dict(row("filing", 2), id="filing_page3_expected_markdown"))

    def test_calibration_excludes_held_group_and_all_resampled_copies(self):
        metric = np.repeat(np.array([[[100., 0.]], [[1., 8.]], [[9., 0.]]]), 4, axis=1)
        qa = metric[:, :1] / 100
        # Eight copies of the target group and four copies of group 1.
        weights = np.array([[8, 4, 1]])
        expected = choices(metric, qa, weights)
        np.testing.assert_array_equal(expected[0, 0, :, :-1], [[1, 1, 1, 1, 1, 0]])
        metric[0, :, :] = [0., 1000.]
        qa[0, :, :] = [0., 1.]
        actual = choices(metric, qa, weights)
        np.testing.assert_array_equal(expected[0, 0, :, :-1], actual[0, 0, :, :-1])
        self.assertNotEqual(expected[0, 0, 0, -1], actual[0, 0, 0, -1])

    def test_table_weighted_evaluation_uses_one_parser_per_group(self):
        metric = np.repeat(np.array([[[2., 0.]], [[0., 1.]]]), 4, axis=1)
        qa = np.array([[[2., 1.], [3., 0.]], [[0., 1.], [0., 1.]]])
        pooled, picks, _ = evaluate(metric, qa, np.array([3, 1]), np.array([[1, 1]]))
        np.testing.assert_array_equal(picks[0, :, 0, POLICIES.index("teds")], [1, 0])
        np.testing.assert_allclose(pooled[0, :, POLICIES.index("teds")], [.25, 0])
        np.testing.assert_allclose(pooled[0, :, POLICIES.index("hindsight")], [.75, 1])
        self.assertEqual(winner(np.array([1., 1.+1e-14, 0.])), 0)

    def test_common_pair_denominator_excludes_ties_in_either_metric(self):
        a, b = np.triu_indices(5, k=1)
        qa, teds, gtrm = [np.array(v) for v in ([1, 0, 0, 1, 0], [0, 0, 2, 1, 1], [3, 2, 3, 1, 0])]
        deltas = [np.sign(x[a]-x[b]) for x in (qa, teds, gtrm)]
        triples = [(q, t, g) for q, t, g in zip(*deltas, strict=True) if q]
        t = [(q, v) for q, v, _ in triples if v]
        g = [(q, v) for q, _, v in triples if v]
        common = [(q, v, w) for q, v, w in triples if v and w]
        expected = [len(triples), len(t), len(g), sum(q == v for q, v in t), sum(q == v for q, v in g),
                    len(common), sum(q == v for q, v, _ in common), sum(q == w for q, _, w in common)]
        self.assertEqual(agreement_counts(*deltas), expected)
        self.assertLess(len(common), len(triples))


if __name__ == "__main__":
    unittest.main()
