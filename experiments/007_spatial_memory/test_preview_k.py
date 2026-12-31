"""Tests for click alignment and K playback geometry without model inference."""
import unittest

import numpy as np

if __package__:
    from . import preview_k as preview
else:
    import preview_k as preview


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.click_and_path = np.array([[4., 3.], [100., 200.], [300., 140.]])
        self.data = {a: self.click_and_path.copy() for a in preview.NAMES}
        for a in preview.NAMES:
            self.data[a + "_valid"] = np.array([1, 0, 1])

    def test_discard_only_click(self):
        points, valid = preview.load_estimates(self.data, self.click_and_path, self.click_and_path)
        self.assertEqual(points.shape, (4, 2, 2))
        np.testing.assert_equal(points[0], self.click_and_path[1:])
        np.testing.assert_equal(valid[0], [False, True])

    def test_require_h3_and_finite_coordinates(self):
        self.data["A"][1, 0] += 1.
        with self.assertRaises(ValueError):
            preview.load_estimates(self.data, self.click_and_path, self.click_and_path)
        self.data["A"] = self.click_and_path.copy()
        self.data["B"][1, 0] = np.nan
        with self.assertRaises(ValueError):
            preview.load_estimates(self.data, self.click_and_path, self.click_and_path)

    def test_identical_zoom_and_offsets_when_arms_reordered(self):
        truth = self.click_and_path[1:]
        xy = np.stack([truth + [k, 0.] for k in (0, 10, 20, 30)])
        scale, shift = preview.crop_plan(xy, truth)
        other_scale, other_shift = preview.crop_plan(xy[::-1], truth)
        self.assertEqual(scale, other_scale)
        np.testing.assert_equal(shift, other_shift)
        pixels = scale * xy + shift
        self.assertTrue(np.all((pixels >= 0.) & (pixels < [384, 216])))
        np.testing.assert_allclose(pixels[3] - pixels[0], [[30 * scale, 0]] * 2)

    def test_frame_count(self):
        lengths = [1800 if case[2] == "sleep" else 96 for case in preview.CASES]
        self.assertEqual(sum(n // case[-1] for n, case in zip(lengths, preview.CASES)), 564)


if __name__ == "__main__":
    unittest.main()
