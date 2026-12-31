"""Camera-plane raster, caller isolation and live replay checks for 007-J."""
from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

if __package__:
    from . import play_h, play_j, render_j, views_j
else:
    import play_h
    import play_j
    import render_j
    import views_j


class TestRendering(unittest.TestCase):
    def setUp(self):
        self.clean = np.zeros((360, 640, 3), np.uint8)
        self.clean.setflags(write=False)

    def test_subpixel_support_and_contact(self):
        # At a vertical edge, color is pure white times antialiasing coverage.
        for d in (16., 24., 25.75, 36.):
            for y in (202., 202.25, 202.75):
                image = render_j.sphere(self.clean, (90, y), d)
                rows = np.flatnonzero(image[:, 90].any(-1))
                bottom = rows[-1] - .5 + image[rows[-1], 90].max()/255.
                top = rows[0] + .5 - image[rows[0], 90].max()/255.
                self.assertAlmostEqual(bottom, y, delta=.012)
                self.assertAlmostEqual(top, y-d, delta=.012)
                center = image[round(y-d/2), 90]
                self.assertGreater(int(center[0])-int(center[2]), 160)
        self.assertFalse(self.clean.any())

    def test_clipped_offscreen_and_color(self):
        image = render_j.sphere(self.clean, (9, 7), 24)
        reference = render_j.sphere(self.clean, (109, 107), 24)
        np.testing.assert_array_equal(image[:50, :50], reference[100:150, 100:150])
        for position in ((-99, 150), (700, 120), (210, -12), (210, 400), (np.nan, 12)):
            self.assertFalse(render_j.sphere(self.clean, position, 24).any())
        blue = render_j.sphere(self.clean, (109, 107), 24, "blue")
        self.assertTrue(blue[95, 109, 2] > blue[95, 109, 0])
        np.testing.assert_array_equal(blue.any(-1), reference.any(-1))

    def test_model_resize_matches_single_frame(self):
        frames = np.random.default_rng(22).integers(256, size=(4, 360, 640, 3), dtype=np.uint8)
        frames.setflags(write=False)
        feet = np.array([[66.25, 90.7], [330, 200], [639, 359], [-40, 50.]])
        sizes = [28.2, 16., 24., 36.]
        predicted = render_j.composite(frames, feet, sizes)
        for image, foot, d, model in zip(frames, feet, sizes, predicted):
            rgb = render_j.sphere(image, foot, d)
            expected = cv2.resize(rgb, (224, 126), interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(expected, model)
        self.assertEqual(render_j.composite(frames[:0], feet[:0], 24.).shape, (0, 126, 224, 3))
        with self.assertRaises(ValueError):
            render_j.composite(frames, feet[:1], sizes)

    def test_display_switch_cannot_change_model_rgb(self):
        foot = np.array([110., 140.])
        result = dict(foot=foot, xy=foot+np.array([110., 1.]), diameter=24.)
        a, b = [views_j.views(self.clean, "C", result, None, 9, [0, 1], skin)
                for skin in views_j.SKINS]
        np.testing.assert_array_equal(a[0], self.clean)
        np.testing.assert_array_equal(b[0], self.clean)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[1], render_j.sphere(self.clean, foot, 24))
        self.assertFalse(np.array_equal(a[2], b[2]))
        self.assertFalse(a[1][:, 200:].any())
        self.assertFalse(a[2][:, :160].any())
        self.assertTrue(a[2][:, 200:].any())
        for image in (a[2], b[2]):
            self.assertLessEqual(abs(int(np.where(image.any(-1))[0].max())-141), 1)
        for arm, info in (("A", result), ("C", None)):
            views = views_j.views(self.clean, arm, info, foot, 0, [0, 0])
            np.testing.assert_array_equal(views[1], self.clean)

    def test_no_label_feedback_and_invalid_steps_counted(self):
        foot = np.array([200., 145.])
        action = np.array([1., 0.])
        initial = play_h.Observation(self.clean, action, foot, foot, 10, "")
        observed = initial._replace(contact=foot+np.array([3., 4.]))
        player = Mock()
        player.step.return_value = dict(foot=foot, diameter=24., xy=foot, valid=False, confidence=.3)
        demo = play_h.Demo(Mock(side_effect=[initial]+[observed]*10), player, Path("group_0000.npz"))
        summary, xy, plan = play_j.scripted(demo, "C")
        self.assertEqual(summary["steps"], 10)
        self.assertEqual(summary["valid_steps"], 0)
        self.assertAlmostEqual(summary["mean_px"], 5.)
        self.assertEqual(plan.shape, (10, 3))
        self.assertEqual(xy.shape, (10, 2))
        self.assertEqual(player.step.call_count, 10)
        source, executed = player.step.call_args.args
        np.testing.assert_array_equal(source, self.clean)
        np.testing.assert_array_equal(executed, action)


if __name__ == "__main__":
    unittest.main()
