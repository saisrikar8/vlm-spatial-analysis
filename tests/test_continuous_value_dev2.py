"""Scoring contract for continuous-value dev2: invalid = error 1, constant answers cannot pass."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_dev2 as d


def rows(groups, answer):
    out = []
    for g in groups:
        for k in range(10):
            t = (k + .5) / 10
            out.append(dict(source_group=g, reference_position=t, predicted_position=answer(g, k, t), tick=None))
    return out


class Dev2ScoringTests(unittest.TestCase):
    def test_accurate_reader_tracks(self):
        s = d.summarize(rows('abc', lambda g, k, t: t + .05), np.random.default_rng(0))
        self.assertTrue(s['tracks_target'])
        self.assertAlmostEqual(s['position_mae'], .05)

    def test_constant_answer_cannot_pass(self):
        s = d.summarize(rows('abc', lambda g, k, t: .5), np.random.default_rng(0))
        self.assertEqual(s['median_group_spearman'], 0.)
        self.assertEqual(s['groups_spearman_undefined'], 3)
        self.assertFalse(s['tracks_target'])

    def test_invalid_answers_count_as_full_error(self):
        s = d.summarize(rows('ab', lambda g, k, t: None if k < 5 else t), np.random.default_rng(0))
        self.assertEqual(s['valid'], 10)
        self.assertAlmostEqual(s['position_mae'], .5)
        self.assertFalse(s['tracks_target'])  # 0.5 MAE is worse than the best constant (0.25)


if __name__ == '__main__':
    unittest.main()
