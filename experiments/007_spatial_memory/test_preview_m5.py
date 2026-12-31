"""Check 007-M5 replay integrity without loading model weights or archived RGB."""
import unittest

import numpy as np

if __package__:
    from . import preview_m5 as preview
else:
    import preview_m5 as preview


class PreviewM5Test(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[50., 50.], [60., 70.], [80., 90.]])
        self.old = dict(seed=42, M0=self.target.copy(), M0_size=np.array([20., 23., 22.]))
        self.data = {key: self.target.copy() for key in "ABCDFG"}
        self.data["seed"] = 42
        for key in "DFG":
            self.data[key+"_accept"] = np.array([True, False])

    def test_distinguishes_fixed_spawn_from_moving_target(self):
        spawn = np.tile(self.target[0], (3, 1))
        safe = np.ones(3, bool)
        preview.check_route(spawn, self.target, safe)
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            preview.check_route(spawn, self.target, ~safe)
        spawn[1, 0] = -1.
        with self.assertRaisesRegex(ValueError, "spawn"):
            preview.check_route(spawn, self.target, safe)
        with self.assertRaisesRegex(ValueError, "target"):
            preview.check_route(self.target, spawn, safe)

    def test_uses_archived_diameter_and_excludes_oracle(self):
        self.data["E"] = np.full_like(self.target, np.nan)
        self.data["F_accept"][0] = False
        points, size, accepted = preview.read_predictions(self.data, self.old, 42, self.target)
        self.assertEqual(points.shape, (6, 3, 2))
        np.testing.assert_equal(size, [23., 22.])
        np.testing.assert_equal(accepted["F"], [False, False])
        np.testing.assert_equal(accepted["G"], [True, False])

    def test_rejects_seed_baseline_and_timing_errors(self):
        with self.assertRaisesRegex(ValueError, "Seed"):
            preview.read_predictions(self.data, self.old, 7, self.target)
        with self.assertRaisesRegex(ValueError, "post-click"):
            preview.read_predictions({**self.data, "D_accept": np.zeros(3, bool)},
                                     self.old, 42, self.target)
        self.data["A"][-1, 0] += 1.
        with self.assertRaises(AssertionError):
            preview.read_predictions(self.data, self.old, 42, self.target)

    def test_locked_routes_and_duration(self):
        self.assertEqual([c[1] for c in preview.CASES], [91, 92, 104, 93, 49, 85, 33, 23])
        self.assertEqual(sum(c[4]//c[5] for c in preview.CASES), 936)
        self.assertIn(preview.POSTER, [(*c[:2], c[4]) for c in preview.CASES])
        self.assertEqual(tuple(preview.ARMS), tuple("ABCDFG"))


if __name__ == "__main__":
    unittest.main()
