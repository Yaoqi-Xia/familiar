"""Causal and archive checks for the stationary 007-K3 comparison."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from . import stationary_k as k
else:
    import stationary_k as k


def translate(u, v):
    return np.array([[1., 0., u], [0., 1., v], [0., 0., 1.]])


class StationaryTest(unittest.TestCase):
    def test_known_first_to_current_translation_ignores_bad_prior(self):
        rng = np.random.default_rng(10074)
        first = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        first = cv2.GaussianBlur(first, (5, 5), .9)
        frame = cv2.warpAffine(first, translate(5, -4)[:2], (640, 360))
        click = np.array([252., 218.])
        r = k.stationary([first, frame], click, [translate(75, 23)])
        np.testing.assert_array_equal(r["reason"], [0])
        np.testing.assert_allclose(r["direct"][0], click+[5, -4], atol=.15)
        np.testing.assert_allclose(r["pre_direct"][0], click+[75, 23])

    def test_textureless_fallback_uses_adjacent_motion(self):
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        click = np.array([161.5, 270.5])
        r = k.stationary([blank]*3, click, [translate(8., 5.), translate(-2., 3.)])
        np.testing.assert_array_equal(r["reason"], [1, 1])
        np.testing.assert_allclose(r["direct"], [click+[8., 5.], click+[6., 8.]])

    def test_fallback_after_accepted_correction_and_prefix(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        click = np.array([165., 200.])
        prior = [translate(1., 2.)]*3
        reads = [(np.array([171., 212.]), 0), (None, 3), (np.array([205., 137.]), 0)]
        with patch.object(k, "direct_read", side_effect=reads):
            full = k.stationary([frame]*4, click, prior)
        with patch.object(k, "direct_read", side_effect=reads[:2]):
            prefix = k.stationary([frame]*3, click, prior[:2])
        for key in full:
            np.testing.assert_array_equal(full[key][:2], prefix[key])
        np.testing.assert_allclose(prefix["direct"][1], [172., 214.])

    def test_update_credit_is_paired(self):
        stats = k.updates(np.array([5., 11., 99., 6.]), np.array([2., 14., 1., 6.]),
                          np.array([True, True, False, True]))
        self.assertEqual(stats["improved"], 1)
        self.assertEqual(stats["worse"], 1)
        self.assertEqual(stats["above10"], 1)
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["gain"], 0.)

    @unittest.skipUnless((k.OUT / "scores.json").is_file(), "Needs the K3 archive")
    def test_camera_has_an_exact_return_by_construction(self):
        clips = json.loads((k.OUT / "scores.json").read_text(encoding="utf-8"))["clips"]
        for i in clips:
            with np.load(k.tracks.source("long", int(i))) as archive:
                self.assertFalse(archive["actions"].any())
                for key in ("eye", "axes", "xy"):
                    np.testing.assert_array_equal(archive[key][0], archive[key][-1])

    @unittest.skipUnless((k.OUT / "scores.json").is_file(), "Needs the K3 archive")
    def test_primary_sleep_baselines_and_full_coverage(self):
        report = json.loads((k.OUT / "scores.json").read_text(encoding="utf-8"))
        self.assertEqual(report["all"]["steps"], 18900)
        s = report["seconds"]["120"]["arms"]
        self.assertAlmostEqual(s["H3"]["end"], 16.73, places=2)
        self.assertAlmostEqual(s["H4"]["end"], 10.58, places=2)
        for subset in report["seconds"].values():
            self.assertEqual(subset["clips"], 6)
            self.assertEqual(sum(subset["reasons"].values()), subset["steps"])
            self.assertLessEqual(sum(subset["updates"][k]["count"]
                                     for k in ("first", "revisit", "recent")), subset["h4_attempts"])


if __name__ == "__main__":
    unittest.main()
