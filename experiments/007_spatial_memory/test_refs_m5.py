"""CPU checks for causal first-reference matching in 007-M5."""
import unittest

import cv2
import numpy as np

if __package__:
    from . import refs_m5 as refs
else:
    import refs_m5 as refs


class FixedReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(1378)
        cls.image = cv2.GaussianBlur(rng.integers(0, 256, (360, 640), dtype='u1'), (3, 3), 0)
        cls.click = np.array([256., 156.])
        cls.motion = np.array([[1., 0., 8.], [0., 1., -4.], [0., 0., 1.]])
        cls.now = cv2.warpPerspective(cls.image, cls.motion, (640, 360))
        cls.hint = cls.motion.copy()
        cls.hint[:2, 2] += [2., 1.]

    def test_online_and_joined_match_known_translation(self):
        single = refs.Single(self.image, self.click)
        multi = refs.Multi(self.image)
        xy, s = single.step(self.now, self.hint)
        h, m = multi.step(self.now, self.hint)
        self.assertTrue(s and m)
        np.testing.assert_allclose(xy, self.click+[8., -4.], atol=.1)
        np.testing.assert_allclose(refs.project(h, refs.GRID), refs.GRID+[8., -4.], atol=.1)
        a = refs.sequence([self.image, self.now], self.click, [self.hint])
        np.testing.assert_array_equal(a['single_ok'], [s])
        np.testing.assert_array_equal(a['multi_ok'], [m])
        np.testing.assert_allclose(a['single'][0], xy)
        np.testing.assert_allclose(a['multi'][0], h)

    def test_texture_and_edge_rejections_return_current_prior(self):
        plain = np.zeros_like(self.image)
        for image, click in ((plain, self.click), (self.image, [3., 52.])):
            xy, ok = refs.Single(image, click).step(self.now, self.hint)
            self.assertFalse(ok)
            np.testing.assert_allclose(xy, refs.project(self.hint, np.asarray(click)))
        h, ok = refs.Multi(plain).step(self.now, self.hint)
        self.assertFalse(ok)
        np.testing.assert_array_equal(h, self.hint)

    def test_first_image_is_not_replaced_and_click_does_not_control_map(self):
        dark = np.zeros_like(self.image)
        a = refs.sequence([self.image, self.now, dark, self.now], self.click, [self.hint]*3)
        b = refs.sequence([self.image, self.now], self.click+[110., 0.], [self.hint])
        for k in ('single', 'single_ok', 'multi', 'multi_ok', 'support'):
            np.testing.assert_array_equal(a[k][0], a[k][-1])
            if k.startswith('multi') or k == 'support':
                np.testing.assert_array_equal(a[k][0], b[k][0])
        self.assertFalse(a['single_ok'][1] or a['multi_ok'][1])
        np.testing.assert_array_equal(a['multi'][1], self.hint)

    def test_map_rejects_poor_support_or_unsafe_change(self):
        ident = np.eye(3)
        x = refs.fixed_points(self.image)
        narrow = x.copy()
        narrow[:, 0] *= .1
        for src, dst in ((x[:9], x[:9]), (narrow, narrow), (x, x+[0., 12.])):
            h, ok = refs.fit(src, dst, ident)
            self.assertFalse(ok)
            np.testing.assert_array_equal(h, ident)


if __name__ == '__main__':
    unittest.main()
