"""Unit and archive checks for the conditional 007-F5.5 geometry controls."""

import unittest

import numpy as np

if __package__:
    from . import geometry_f5 as g
else:
    import geometry_f5 as g


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.anchors, self.walk = g.geometry()
        self.safe = np.ones((360, 640), bool)
        self.H = np.array([[200., 120., 319.5], [6., -88., 179.5], [.05, .42, 1.]])

    def test_controlled_queries(self):
        self.assertEqual(self.anchors.shape, (9, 2))
        self.assertEqual(self.walk.shape, (96, 2))
        self.assertEqual(len(np.unique(self.walk, axis=0)), 96)
        distance = np.linalg.norm(self.walk[:, None] - self.anchors, axis=2)
        self.assertGreaterEqual(float(distance.min()), .04 - 1.e-8)
        traveled = np.linalg.norm(self.walk - np.roll(self.walk, 1, axis=0), axis=1)
        self.assertLessEqual(traveled.max(), .01)
        self.assertAlmostEqual(traveled.sum(), .8)
        w = g.local_weights(self.anchors, self.walk)
        self.assertTrue(((w > 0).sum(1) <= 4).all())
        np.testing.assert_allclose(w @ self.anchors, self.walk, atol=1.e-8)
        with self.assertRaises(ValueError):
            g.local_weights(self.anchors, self.walk + 1.)

    def test_exact_affine_and_independent_noise(self):
        self.H[2, :2] = 0.
        _, ref, truth, slope = g.sample_patch(self.H, self.safe, 31, self.anchors, self.walk)
        samples = g.observations(ref, 31)
        np.testing.assert_allclose(samples["iid3"] - ref, (samples["iid1"] - ref)*3.)
        self.assertGreater(np.abs((samples["iid3"] - ref).std(axis=1)).mean(), 0.)
        clean = g.estimate(self.anchors, self.walk, samples["clean"], slope)
        self.assertEqual(set(clean), set(g.LABELS))
        for predicted in clean.values():
            np.testing.assert_allclose(predicted[0], truth, atol=1.e-7, rtol=0.)

    def test_projective_fit_and_systematic_bias(self):
        _, ref, truth, slope = g.sample_patch(self.H, self.safe, 18, self.anchors, self.walk)
        samples = g.observations(ref, 18)
        clean = g.estimate(self.anchors, self.walk, samples["clean"], slope)
        shift = samples["shared3"][:, :1] - ref[:1]
        moved = g.estimate(self.anchors, self.walk, samples["shared3"], slope)
        np.testing.assert_allclose(clean["projective"][0], truth, atol=1.e-7, rtol=0.)
        self.assertGreater(np.linalg.norm(clean["affine"] - truth), 1.)
        for key in g.LABELS:
            np.testing.assert_allclose(moved[key], clean[key] + shift, atol=1.e-7, rtol=0.)

    def test_reject_unsafe_patch(self):
        with self.assertRaisesRegex(ValueError, "safe patch"):
            g.sample_patch(self.H, ~self.safe, 0, self.anchors, self.walk)

    @unittest.skipUnless((g.ROOT / "data_f5" / "scene_0191.npz").is_file(),
                         "Requires the original F5 probe archive")
    def test_independent_camera_check(self):
        # Reproject using eye pose and image intrinsics, independent of the saved H.
        for i in range(g.N_SCENES):
            with np.load(g.ROOT / "data_f5" / f"scene_{i:04d}.npz") as z:
                center, anchors, truth, _ = g.sample_patch(z["H"], z["safe_mask"], int(z["seed"]),
                                                          self.anchors, self.walk)
                sites = np.vstack((self.anchors, self.walk)) + center
                local = (np.pad(sites, ((0, 0), (0, 1))) - z["eye"]) @ z["axes"]
                uv = local[:, :2] * [-z["focal"], z["focal"]] / local[:, 2:] + [319.5, 179.5]
                np.testing.assert_allclose(np.vstack((anchors, truth)), uv, atol=1.e-5, rtol=0.)


if __name__ == "__main__":
    unittest.main()
