"""Intervention timing, directional statistics and rasterization controls."""
import unittest

import cv2
import numpy as np
import torch

if __package__:
    from . import intervene_j as j
else:
    import intervene_j as j


class InterventionTests(unittest.TestCase):
    def test_aligned_render_matches_native(self):
        cv2.setNumThreads(1)
        rgb = j.cache_j.read_rgb("pilot", 0)[1:]
        rng = np.random.default_rng(70801)
        feet = rng.uniform((-30, -30), (665, 435), (96, 2)).astype("f")
        diam = rng.uniform(9, 57, 96).astype("f")
        clean = j.cache_j.resized(rgb, feet, diam, "A")
        for name, (xy, d, color) in j.variants(feet, diam).items():
            if name == "clean":
                continue
            small = j.localized(rgb, clean, xy, d, color)
            full = j.cache_j.resized(rgb, xy, d, "C", color)
            np.testing.assert_array_equal(small, full, err_msg=name)

    def test_independent_variants(self):
        foot, d = np.array([[9., 13.]], "f"), np.array([24.], "f")
        inputs = j.variants(foot, d)
        self.assertEqual(tuple(inputs), j.CASES)
        np.testing.assert_array_equal(inputs["dx-20"][0], [[-11, 13]])
        np.testing.assert_array_equal(inputs["size36"][1], [36])
        self.assertEqual(inputs["blue"][2], "blue")
        np.testing.assert_array_equal(foot, [[9., 13.]])
        np.testing.assert_array_equal(d, [24.])

    def test_signed_response_and_recovery(self):
        base = np.full((2, 96, 3), [100., 100., 1.], dtype="f")
        outputs = {"ordinary": base}
        for x in j.SHIFTS:
            outputs[f"dx{x:+}"] = base + [.5*x, 0., 0.]
        outputs[j.PULSE] = np.stack([
            j.impulse(torch.tensor(b), torch.tensor(r)).numpy()
            for b, r in zip(base, outputs["dx+20"], strict=True)])
        cue = np.ones((2, 96, 4))
        result = j.summarize(outputs, base[..., :2], cue)
        self.assertEqual(outputs[j.PULSE][0, 39, 0], 110.)
        self.assertEqual(result["horizontal_follow"]["5"]["mean_signed"], .5)
        self.assertEqual(result["affected_at_impulse"], 2)
        self.assertEqual(result["recovery_by_lag"]["1"]["recovered_among_affected"], 2)
        outputs[j.PULSE][0, 38, 0] -= 1.
        with self.assertRaises(AssertionError):
            j.summarize(outputs, base[..., :2], cue)


if __name__ == "__main__":
    unittest.main()
