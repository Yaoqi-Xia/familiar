"""Synthetic motion metrics, cluster sampling and acceptance boundaries."""

import unittest

import numpy as np

if __package__:
    from .score_f import acceptance, contrast, summarize
else:
    from score_f import acceptance, contrast, summarize


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.action = np.zeros((4, 450, 2))
        self.action[0, :30, 0] = 1.
        self.action[1, :30, 0] = -1.
        self.action[2, :30, 0] = 1.
        self.action[2, 30:60, 0] = -1.
        self.action[3, :, 1] = 1.
        self.xy = np.pad(self.action.cumsum(1), ((0, 0), (1, 0), (0, 0))) + 100
        self.meta = dict(rig=np.array(["fixed", "fixed", "varied", "varied"]),
                         kind=np.array(["stop_go", "stop_go", "rectangle", "piecewise"]),
                         seed=np.array([1, 1, 2, 3]), pair=np.array([1, 1, -1, -1]),
                         surface=np.array(["wood"]*4))

    def score(self, pred):
        return summarize(pred, self.xy, self.action, self.meta)

    def test_identity(self):
        result = self.score(self.xy)
        self.assertTrue(all(acceptance(result, result).values()))
        self.assertEqual(result["pairs"]["correct"], 1)
        self.assertEqual(result["pairs"]["separation"], 60)
        self.assertEqual(result["stop10_n"], 3)
        self.assertEqual(result["moving_n"], 570)
        self.assertEqual(result["continuous"]["30"], 0)

    def test_wrong_stationary(self):
        pred = np.zeros_like(self.xy) + 100
        result = self.score(pred)
        self.assertEqual(result["angle45"], 0)
        self.assertEqual(result["stop10"], 0)
        self.assertEqual(result["stop10_position"], 20)
        self.assertEqual(result["pairs"]["correct"], 0)
        self.assertEqual(result["pairs"]["vector_error"], 60)
        self.assertEqual(result["step"], 570 / 1800)
        self.assertEqual(result["moving_step"], 1)
        self.assertFalse(acceptance(result, result)["mean"])

    def test_bootstrap_excludes_click(self):
        pred = self.xy.copy()
        pred[:, 1:, 0] += 3
        arms = dict(F1=self.xy, F2=pred, F3=pred, F4=self.xy)
        report = contrast(arms, self.xy, self.meta)
        self.assertEqual(report["F2-F1"]["ci95"], [3, 3])
        self.assertEqual(report["F4-F3"]["delta"], -3)
        self.assertEqual(report["F3-F2"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
