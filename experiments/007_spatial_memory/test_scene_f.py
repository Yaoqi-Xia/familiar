"""007-F simulator tests. These checks do not run a model."""

from collections import Counter
import unittest

import mujoco as mj
import numpy as np

if __package__:
    from . import scene_f as gen
else:
    import scene_f as gen


class BodyDataTest(unittest.TestCase):
    def test_schedule(self):
        seeds = set()
        for split, total in gen.COUNT.items():
            rows = list(gen.schedule(split))
            self.assertEqual(rows, list(gen.schedule(split)))
            indices, fixed, motions = [], 0, Counter()
            for i, seed, kind, rig, pair in rows:
                self.assertNotIn(seed, seeds)
                seeds.add(seed)
                size = 2 if pair >= 0 else 1
                indices.extend(range(i, i + size))
                fixed += size * (rig == "fixed")
                motions[kind] += size
                if pair >= 0:
                    self.assertEqual(kind, "stop_go")
                    self.assertEqual(pair, seed)
            self.assertEqual(indices, list(range(total)))
            self.assertLessEqual(abs(fixed - total / 4), 1)
            self.assertEqual(len(rows), total - total // 16)
            self.assertEqual(set(motions), set(gen.KINDS))
            target = [.10, .15, .15, .15, .10, .15, .10, .10]
            for kind, fraction in zip(gen.KINDS, target):
                self.assertLessEqual(abs(motions[kind] - fraction * total), 1.)

    def test_actions(self):
        rng = np.random.default_rng(378)
        for n in (96, 450):
            for kind in gen.KINDS:
                for _ in range(20):
                    a = gen._actions(rng, kind, n, kind == "stop_go")
                    self.assertEqual(a.shape, (2 if kind == "stop_go" else 1, n, 2))
                    self.assertLessEqual(np.linalg.norm(a, axis=-1).max(), 1.000001)
                    if kind in ("rectangle", "back_forth"):
                        np.testing.assert_allclose(a.sum(axis=1, dtype=float), 0, atol=1e-7)
                    if kind == "stop_go":
                        np.testing.assert_array_equal(a[0], -a[1])
                        self.assertFalse(a[:, -(30 if n == 96 else 180):].any())
                        self.assertTrue(a[0].any())
                    if kind == "piecewise":
                        self.assertTrue((np.linalg.norm(a, axis=2) > 0).all())

    def check_clip(self, clip, steps):
        rgb, safe = clip["rgb"], clip["safe_mask"]
        self.assertEqual((rgb.shape, rgb.dtype), ((360, 640, 3), np.uint8))
        self.assertEqual((safe.shape, safe.dtype), ((360, 640), np.bool_))
        self.assertEqual((clip["fps"], clip["radius_m"], clip["step_m"]), (15, .025, .01))
        world, xy, a = clip["world"], clip["xy"], clip["actions"]
        self.assertEqual((world.shape, world.dtype), ((steps + 1, 2), np.float32))
        self.assertEqual((xy.shape, xy.dtype), ((steps + 1, 2), np.float32))
        self.assertEqual((a.shape, a.dtype), ((steps, 2), np.float32))
        self.assertLessEqual(np.linalg.norm(a, axis=1).max(), 1.000001)
        np.testing.assert_allclose(np.diff(world, axis=0), a * .01, atol=1.2e-7, rtol=0)
        self.assertTrue(np.all((xy >= 0) & (xy < [639, 359])))
        x, y = np.rint(xy).astype(int).T
        self.assertTrue(safe[y, x].all())
        np.testing.assert_allclose(gen.project(clip["H"], world), xy, atol=5e-5, rtol=0)
        # Independently intersect rays through the saved contacts with the tabletop.
        eye, axes, focal = clip["eye"], clip["axes"], clip["focal"]
        rays = np.column_stack(((xy - [319.5, 179.5]) * [1, -1] / focal,
                                -np.ones(len(xy)))) @ axes.T
        hit = eye - rays * (eye[2] / rays[:, 2:])
        np.testing.assert_allclose(hit[:, :2], world, atol=1e-6, rtol=0)
        if clip["kind"] in ("still", "rectangle", "back_forth"):
            np.testing.assert_array_equal(xy[0], xy[-1])
        if clip["kind"] == "still":
            self.assertFalse(a.any())
        if clip["kind"] == "stop_go":
            tail = 180 if steps == 450 else 30
            self.assertFalse(a[-tail:].any())
            self.assertFalse(np.diff(xy[-tail - 1:], axis=0).any())

    @unittest.skipUnless((gen.DEFAULT / "val" / "clip_0127.npz").is_file(),
                         "Requires generated 007-F validation data")
    def test_rasterized_contacts(self):
        """Project an isolated 10 mm calibration sphere at each sampled foot."""
        model = mj.MjModel.from_xml_string("""
            <mujoco>
              <statistic extent="2"/>
              <visual><global offwidth="640" offheight="360"/></visual>
              <worldbody>
                <camera name="check"/>
                <body mocap="true"><geom type="sphere" size=".01"/></body>
              </worldbody>
            </mujoco>""")
        data = mj.MjData(model)
        errors = []
        with mj.Renderer(model, 360, 640) as camera:
            camera.enable_segmentation_rendering()
            for i in range(0, 128, 5):
                with np.load(gen.DEFAULT / "val" / f"clip_{i:04d}.npz") as clip:
                    model.cam_fovy[0] = np.rad2deg(2 * np.arctan(180 / clip["focal"]))
                    model.cam_pos[0] = clip["eye"]
                    mj.mju_mat2Quat(model.cam_quat[0], clip["axes"].ravel())
                    points, labels = clip["world"], clip["xy"]
                for step in (0, 24, 48, 72, 96):
                    data.mocap_pos[0, :2] = points[step]
                    mj.mj_forward(model, data)
                    camera.update_scene(data, camera="check")
                    y, x = np.nonzero(camera.render()[..., 0] == 0)
                    self.assertTrue(len(x), (i, step))
                    errors.append(np.linalg.norm(labels[step] - [x.mean(), y.mean()]))
        print("Contact raster checks", len(errors), "median/p95/max px",
              np.percentile(errors, [50, 95, 100]))
        self.assertLess(max(errors), .5)

    @unittest.skipUnless((gen.DEFAULT / "long" / "clip_0031.npz").is_file(),
                         "Requires generated 007-F data")
    def test_archives(self):
        fixed_H = None
        for split, total in gen.COUNT.items():
            folder = gen.DEFAULT / split
            self.assertEqual(len(list(folder.glob("clip_*.npz"))), total)
            for i, seed, kind, rig, pair in gen.schedule(split):
                with self.subTest(split=split, index=i):
                    for j in range(i, i + 1 + (pair >= 0)):
                        with np.load(folder / f"clip_{j:04d}.npz") as archive:
                            clip = dict(archive)
                        self.assertEqual((clip["seed"], clip["kind"], clip["rig"], clip["pair"]),
                                         (seed, kind, rig, pair))
                        self.assertIn(clip["surface"], gen.sim.SURFACES)
                        self.check_clip(clip, 450 if split == "long" else 96)
                        if rig == "fixed":
                            if fixed_H is None:
                                fixed_H = clip["H"]
                            np.testing.assert_array_equal(clip["H"], fixed_H)
                        if j == i:
                            first = clip
                        else:
                            for key in ("rgb", "H", "safe_mask"):
                                np.testing.assert_array_equal(first[key], clip[key])
                            np.testing.assert_array_equal(first["xy"][0], clip["xy"][0])
                            np.testing.assert_array_equal(first["actions"], -clip["actions"])
                            self.assertGreater(np.linalg.norm(first["xy"][-1] - clip["xy"][-1]), 1.)


if __name__ == "__main__":
    unittest.main()
