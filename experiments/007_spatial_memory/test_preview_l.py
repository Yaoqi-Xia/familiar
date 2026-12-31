"""Validate 007-L alignment and cropping without reading simulator archives."""
import unittest

import numpy as np

if __package__:
    from . import preview_l as preview
else:
    import preview_l as preview


class PreviewTest(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[100., 230.], [161., 197.], [20., 22.]])
        self.data = {a: self.target.copy() for a in preview.NAMES}
        self.data.update({a+"_size": np.array([24., 25., 26.]) for a in preview.NAMES})

    def test_excludes_click_and_checks_all_starting_positions(self):
        self.data["P2"][1, 0] += 2.
        points, size = preview.read_predictions(self.data, self.target)
        self.assertEqual(points.shape, (5, 2, 2))
        self.assertEqual(points[2, 0, 0], 163.)
        np.testing.assert_equal(size[0], [25., 26.])
        self.data["P4"][0, 0] += 1.
        with self.assertRaises(AssertionError):
            preview.read_predictions(self.data, self.target)

    def test_rejects_bad_or_unsynchronized_diameter(self):
        for bad in ([24., 0., 26.], [24., np.nan, 26.], [25., 26.]):
            self.data["P3_size"] = bad
            with self.assertRaises(ValueError):
                preview.read_predictions(self.data, self.target)

    def test_divergent_arm_never_hides_target(self):
        points, size = preview.read_predictions(self.data, self.target)
        points[3] = [[-1e9, 1e9], [1e8, -1e8]]
        scale, offsets = preview.crop_plan(points, self.target[1:], np.vstack([size, size[0]]))
        center = self.target[1:] * scale + offsets
        self.assertGreaterEqual(scale, 1.25)
        self.assertTrue(np.all(center >= 17.))
        self.assertTrue(np.all(center <= np.array([preview.W, preview.H])-18))


if __name__ == "__main__":
    unittest.main()
