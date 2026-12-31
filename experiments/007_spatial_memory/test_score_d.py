"""Synthetic checks for matched scene comparisons and interruption handling."""

from types import SimpleNamespace
import unittest

import numpy as np

from score_d import aggregate, contrast, per_scene


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.zeros((2, 18, 2), dtype=int)
        self.truth[0, 2:6, 0] = 1
        self.truth[1, 1:9, 1] = 2
        self.xy = np.zeros((*self.truth.shape, 2))
        self.group = SimpleNamespace(vis=self.truth, xy=self.xy, kinds=["occlusion", "out_of_view"])

    def test_clean_requires_hiding_and_timely_visible_return(self):
        shown = np.zeros_like(self.truth)
        stats, events = per_scene(self.group, self.xy, shown)
        self.assertEqual(aggregate(stats["all_returned"]), 1.)
        self.assertEqual(aggregate(stats["all_clean"]), 0.)
        self.assertIsNone(aggregate(stats["regular_px640"]))
        hidden = self.truth.copy()
        hidden[0, 3, 0] = 0
        stats, _ = per_scene(self.group, self.xy, hidden)
        self.assertEqual(aggregate(stats["all_clean"]), .5)
        self.assertEqual(aggregate(stats["long_clean"]), 1.)
        self.assertEqual(aggregate(stats["short_clean"]), 0.)
        pred = self.xy.copy()
        pred[0, 6:13, 0, 0] = 2.51
        pred[0, 13, 0, 0] = 2.5
        pred[1, 9:17, 1, 0] = 3.
        stats, events = per_scene(self.group, pred, self.truth)
        self.assertEqual([e["clean"] for e in events], [True, False])

    def test_second_gap_stops_the_timer(self):
        self.truth[0, 8:10, 0] = 1
        pred = self.xy.copy()
        pred[0, 6:8, 0, 0] = 4.
        _, events = per_scene(self.group, pred, self.truth)
        self.assertEqual([e["returned"] for e in events], [False, True, True])

    def test_bootstrap_keeps_scene_denominators(self):
        full = (np.array([9., 1.]), np.array([3, 1]))
        control = (np.array([12., 2.]), np.array([3, 1]))
        delta = contrast(full, control, np.array([[0, 0], [1, 0], [1, 1]]))
        self.assertEqual(delta["full_minus_control"], -1.)
        self.assertEqual(delta["interval_95"], [-1., -1.])
        self.assertEqual(delta["full_smaller"], 2)


if __name__ == "__main__":
    unittest.main()
