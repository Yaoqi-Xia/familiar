"""Synthetic checks on the CPU controls and equivalence to original 004."""

import unittest

import cv2
import numpy as np

from classic_e import AnchorTracker, E1, E2, Pin


def shifted(image, dx, dy):
    affine = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, affine, (image.shape[1], image.shape[0]))


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(2)
        values = np.random.default_rng(343).integers(0, 256, (360, 640), np.uint8)
        cls.gray = cv2.GaussianBlur(values, (7, 7), 1.2)
        cls.rgb = cv2.cvtColor(cls.gray, cv2.COLOR_GRAY2RGB)
        cls.xy = np.float32([[165, 106], [410, 240], [238, 199], [346, 75]])

    def test_004_equivalence_including_fallback_and_recovery(self):
        adapter = E1(self.rgb, self.xy)
        pins = [Pin(self.gray, tuple(map(int, p)), AnchorTracker) for p in self.xy]
        hits = set()
        for frame in (shifted(self.rgb, 5, 10), np.zeros_like(self.rgb),
                      shifted(self.rgb, 86, -7), shifted(self.rgb, -35, 9), self.rgb):
            xy, vis = adapter.step(frame, None, None)
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            for i, pin in enumerate(pins):
                point, reason = pin.locate(gray)
                hits.add(reason)
                self.assertEqual(vis[i] == 0, point is not None)
                if point is None:
                    self.assertTrue(np.isnan(xy[i]).all())
                else:
                    np.testing.assert_array_equal(xy[i], np.float32(point))
        self.assertTrue({"keyframe", "local", "few_matches"} <= hits, hits)

    def test_rejected_clicks_cannot_be_rescued_by_c(self):
        blank = np.zeros_like(self.rgb)
        for first, clicks in ((blank, self.xy), (self.rgb, self.xy * 0)):
            control = E1(first, clicks)
            self.assertFalse(control.initialized.any())
            xy, vis = control.step(self.rgb, self.xy, np.zeros(4))
            self.assertTrue(np.isnan(xy).all())
            self.assertTrue((vis == 1).all())

    def test_e2_subpixel_sign_and_unchanged_visibility(self):
        clicks = self.xy + [.3, .4]
        c = E2(self.rgb, clicks)
        target = clicks + [19.5, -3.25]
        coarse = np.float32(target + [33.7, -21.1])
        original = coarse.copy()
        state = np.uint8([0, 1, 2, 0])
        xy, vis = c.step(shifted(self.rgb, 19.5, -3.25), coarse, state)
        np.testing.assert_allclose(xy, target, atol=.2)
        np.testing.assert_array_equal(original, coarse)
        np.testing.assert_array_equal(vis, state)
        self.assertEqual(xy.dtype, np.float32)

    def test_e2_falls_back_on_weak_or_ambiguous_or_missing_targets(self):
        stripes = np.repeat(np.uint8(np.indices((360, 640))[1] // 7 % 2 * 255)[..., None], 3, 2)
        for first, frame in ((stripes, stripes), (np.zeros_like(self.rgb), self.rgb),
                             (self.rgb, np.zeros_like(self.rgb)), (self.rgb, shifted(self.rgb, 100, 0))):
            coarse = self.xy + 6
            xy, _ = E2(first, self.xy).step(frame, coarse, np.zeros(4))
            np.testing.assert_array_equal(xy, coarse)
