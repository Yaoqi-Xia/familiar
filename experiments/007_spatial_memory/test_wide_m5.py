"""007-M5 W checks for unchanged reference selection and the two removed limits."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from . import refs_m5 as ref, wide_m5 as wide
else:
    import refs_m5 as ref, wide_m5 as wide


class WideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(71)
        cls.first = cv2.GaussianBlur(rng.integers(0, 256, (360, 640), dtype='u1'), (3, 3), 0)
        cls.x = ref.fixed_points(cls.first)
        cls.eye = np.eye(3)

    def test_same_fixed_points_and_small_motion(self):
        model = wide.Wide(self.first)
        original = ref.Multi(self.first)
        np.testing.assert_array_equal(model.points, original.points)
        np.testing.assert_array_equal(model.texture, original.texture)
        frame = np.roll(self.first, 3, axis=1)
        old, valid = original.step(frame, self.eye)
        new, ok = model.step(frame, self.eye)
        self.assertTrue(ok and valid)
        np.testing.assert_array_equal(new, old)

    def test_forward_lk_over_nine_retains_reverse_check(self):
        model = wide.Wide(self.first)
        frame = self.first.copy()
        for error in (0., 2.):
            def fake_lk(a, b, x, hint, **options):
                self.assertEqual(options, ref.LK)
                shift = 12. if a is model.first else error
                xy = hint+np.array([shift, 0.], dtype='f')
                return xy, np.ones((len(x), 1), 'u1'), np.zeros((len(x), 1), 'f')

            with patch.object(cv2, 'calcOpticalFlowPyrLK', side_effect=fake_lk):
                h, ok = model.step(frame, self.eye)
            self.assertEqual(ok, error == 0.)
            self.assertAlmostEqual(h[0, 2], 12. if ok else 0., places=5)

    def test_displacement_limit_replaced_by_numerical_range_only(self):
        for shift, expected in ((12., True), (-42., True), (1300., False), (-1300., False)):
            y = self.x+[shift, 0.]
            self.assertFalse(ref.fit(self.x, y, self.eye)[1])
            h, ok = wide.fit(self.x, y, self.eye)
            self.assertEqual(ok, expected)
            if not ok:
                np.testing.assert_array_equal(h, self.eye)

    def test_keep_coverage_inverse_and_grid_depth_checks(self):
        for x, h in ((self.x[:9], self.eye), (self.x, np.zeros((3, 3))),
                     (self.x, np.diag([1., 1., -1.]))):
            result, ok = wide.fit(x, x, h)
            self.assertFalse(ok)
            np.testing.assert_array_equal(result, h)
        plain = np.zeros_like(self.first)
        self.assertFalse(wide.Wide(plain).step(plain, self.eye)[1])


if __name__ == '__main__':
    unittest.main()
