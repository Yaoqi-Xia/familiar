"""007-M replay alignment, reference selection and temporal scoring checks."""
import unittest

import numpy as np

if __package__:
    from . import preview_m as preview
else:
    import preview_m as preview


class PreviewMTest(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[60., 70.], [100., 90.], [120., 99.]])
        self.data = {key: self.target.copy() for key in preview.ARMS}
        self.data["M0_size"] = np.array([24., 25., 26.])
        for key in ("B", "C", "R", "D"):
            self.data[key+"_accept"] = np.array([True, False])
            self.data[key+"_ref"] = np.array([0, 0])

    def test_first_and_recent_reference_and_rejection(self):
        self.data["D_accept"][1] = True
        self.data["D_ref"][1] = 1
        points, size, decisions = preview.read_predictions(self.data, self.target)
        self.assertEqual(points.shape, (5, 3, 2))
        np.testing.assert_equal(size, [25., 26.])
        self.assertNotIn("M0", decisions)
        np.testing.assert_equal(decisions["C"], [0, -1])
        np.testing.assert_equal(decisions["D"], [0, 1])

    def test_rejects_noncausal_and_misaligned_arrays(self):
        for key, value in (("B_ref", [1, 1]), ("C_accept", [False, True, False]),
                           ("M0_size", [24., 25.]), ("M0_size", [24., 25., 0.])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                preview.read_predictions({**self.data, key: np.array(value)}, self.target)

    def test_scores_motion_error_and_first_step_at_native_rate(self):
        self.data["B"][1:, 0] += [21., 1.]
        points, _, _ = preview.read_predictions(self.data, self.target)
        inverse = np.broadcast_to(np.eye(3), (2, 3, 3))
        error, jumps, desk = preview.measurements(points, self.target, inverse, 2.)
        np.testing.assert_equal(error[1], [21., 1.])
        np.testing.assert_equal(jumps[1], [True, False])
        np.testing.assert_equal(desk[1], [10.5, .5])
        self.assertFalse(jumps[0].any())

    def test_fixed_selection_includes_comparable_poster_and_k3_stress_case(self):
        self.assertEqual(preview.CASES[:-1], preview.ui.CASES)
        self.assertEqual(preview.CASES[-1][:2], ("long", 20))
        self.assertEqual(sum(n//speed for *_, n, speed in preview.CASES), 894)
        self.assertIn(preview.POSTER, [(*c[:2], c[4]) for c in preview.CASES])


if __name__ == "__main__":
    unittest.main()
