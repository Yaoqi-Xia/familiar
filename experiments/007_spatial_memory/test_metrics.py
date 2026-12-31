"""Synthetic regression tests for the spatial-memory score."""

import json
import unittest

import numpy as np

from metrics import formal_score, recovery_events, score


class MetricsTest(unittest.TestCase):
    def test_scale_query_exclusion_and_false_negatives(self):
        vis = np.zeros((8, 48, 4), dtype=np.int32)
        xy = np.zeros((*vis.shape, 2), dtype=np.float32)
        xy[..., 0] = [100, 200, 300, 400]
        pred = xy + [6, 8]
        pred[:, 0] = np.nan
        result = score(xy, vis, pred, np.ones_like(vis))
        self.assertEqual(result["count"], 8 * 47 * 4)
        self.assertEqual(result["mean_px224"], 3.5)
        self.assertEqual(result["p95_px640"], 10)
        self.assertEqual(result["visibility_accuracy"], 0)
        self.assertEqual(result["visible_reported_occluded_rate"], 1)
        self.assertIsNone(result["recall"]["occluded"])
        self.assertIsNone(result["first_visible_after"]["occluded"]["mean_px224"])
        json.dumps(result, allow_nan=False)

    def test_first_return_after_each_hidden_class(self):
        vis = np.array([0, 1, 1, 0, 0, 2, 0]).reshape(1, 7, 1)
        flags = np.array([2, 0, 1, 1, 0, 2, 0]).reshape(vis.shape)
        xy = np.zeros(vis.shape + (2,))
        xy[vis != 0] = np.nan
        pred = xy.copy()
        pred[0, [3, 4, 6], 0, 0] = [10, 100, 20]
        result = score(xy, vis, pred, flags)
        events = recovery_events(xy, vis, pred, flags)
        self.assertEqual([e["display_delay_frames"] for e in events], [1, 0])
        self.assertEqual([e["accurate_delay_frames"] for e in events], [None, None])
        self.assertEqual(result["confusion_matrix"], [[2, 1, 0], [1, 1, 0], [0, 0, 1]])
        self.assertAlmostEqual(result["visibility_accuracy"], 4 / 6)
        self.assertEqual(result["occluded_reported_visible_rate"], .5)
        self.assertEqual(result["p50_px640"], 20)
        self.assertAlmostEqual(result["p95_px640"], 92)
        returns = result["first_visible_after"]
        self.assertEqual(returns["occluded"]["reported_visible"], 0)
        self.assertEqual(returns["occluded"]["mean_px640"], 10)
        self.assertEqual(returns["out_of_view"]["mean_px640"], 20)
        self.assertIsNone(result["identity"]["other_visible_target_closer_rate"])
        json.dumps(result, allow_nan=False)

    def test_swapped_collapsed_and_hidden_targets(self):
        vis = np.array([[[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]]])
        xy = np.zeros((*vis.shape, 2))
        xy[..., 0] = [0, 100, 200, 50]
        pred = xy.copy()
        pred[0, 1, :, 0] = [100, 0, 200, 0]
        pred[0, 2, :, 0] = [50, 50, 200, 50]
        diag = score(xy, vis, pred, vis)["identity"]
        self.assertEqual(diag["visible_points_with_peers"], 6)
        self.assertEqual(diag["other_visible_target_closer"], 2)
        self.assertAlmostEqual(diag["other_visible_target_closer_rate"], 2 / 6)
        self.assertAlmostEqual(diag["pair_collapse_rate"], 1 / 6)

    def test_invalid_predictions_never_silently_drop_visible_points(self):
        vis = np.zeros((1, 2, 1), dtype=int)
        xy = np.zeros((*vis.shape, 2))
        for args in ((xy, vis, xy[:, :1], vis), (xy, vis, xy, vis + 3),
                     (xy, vis, xy + np.nan, vis + 1), (xy, vis + 1, xy, vis)):
            with self.assertRaises(ValueError):
                score(*args)


class FormalMetricsTest(unittest.TestCase):
    def test_baseline_and_visibility_filter(self):
        vis = np.zeros((1, 3, 1), dtype=int)
        xy = np.zeros(vis.shape + (2,))
        xy[0, 1:, 0, 0] = [2.5, 10]
        pred = np.zeros_like(xy)
        flags = vis.copy()
        flags[0, 2, 0] = 1
        report = formal_score(xy, vis, pred, flags)
        for k, v in score(xy, vis, pred, flags).items():
            self.assertEqual(report[k], v)
        self.assertEqual(report["p50_px720"], 12.5)
        self.assertAlmostEqual(report["p95_px720"], 19.25)
        self.assertEqual(report["visible_coverage"], .5)
        self.assertEqual(report["shown_visible"]["p95_px720"], 5)
        self.assertEqual(report["accurate_visible_rate"], .5)
        self.assertEqual(report["hold_first"]["mean_px720"], report["mean_px720"])
        self.assertEqual(report["from_click"]["still_within_5px720_rate"], 1)
        self.assertIsNone(report["recovery"]["all"]["rate_0_5s"])
        json.dumps(report, allow_nan=False)

    def test_return_thresholds_and_ended_interval(self):
        vis = np.zeros((1, 12, 3), dtype=int)
        vis[0, 1] = [1, 2, 1]
        vis[0, 4, 2] = 2
        xy = np.zeros(vis.shape + (2,))
        xy[vis != 0] = np.nan
        pred = xy.copy()
        pred[0, 2:9, 0, 0] = 2.51
        pred[0, 9, 0, 0] = 2.5
        flags = vis.copy()
        flags[0, 2:10, 1] = 2
        flags[0, 2:4, 2] = 1
        report = formal_score(xy, vis, pred, flags)
        recovery = report["recovery"]
        self.assertEqual([e["delay_frames"] for e in recovery["events"]], [7, 8, None, 0])
        self.assertEqual(recovery["all"]["rate_0_5s"], .5)
        self.assertEqual(recovery["occluded"]["unrecovered"], 1)
        self.assertEqual(recovery["out_of_view"]["late"], 1)
        self.assertAlmostEqual(recovery["all"]["median_delay_s"], 7 / 15)
        json.dumps(report, allow_nan=False)

    def test_no_display_and_invalid_click(self):
        vis = np.zeros((1, 2, 1), dtype=int)
        xy = np.zeros(vis.shape + (2,))
        report = formal_score(xy, vis, xy, vis + 1)
        self.assertIsNone(report["shown_visible"]["p95_px720"])
        self.assertEqual(report["accurate_visible_rate"], 0)
        self.assertIsNone(report["from_click"]["still_within_5px720_rate"])
        json.dumps(report, allow_nan=False)
        vis[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            formal_score(xy, vis, xy, vis)

    def test_nearest_click_is_in_same_clip(self):
        vis = np.zeros((2, 2, 2), dtype=int)
        xy = np.zeros(vis.shape + (2,))
        xy[0, :, :, 0] = [0, 100]
        xy[1, :, :, 0] = [90, 10]
        pred = xy.copy()
        pred[0, 1, :, 0] = [90, 10]
        diag = formal_score(xy, vis, pred, vis)["from_nearest_click"]
        self.assertEqual(diag["mean_px720"], 10)
        self.assertEqual(diag["other_click_closer_rate"], .5)


if __name__ == "__main__":
    unittest.main()
