"""007-C2 generation checks. Only training archives may be opened here."""

from collections import Counter
from pathlib import Path
import unittest
from zipfile import ZipFile

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_c2 as sim
else:
    import scene_c2 as sim


TRAIN = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "data_c2" / "train"
CHECKS = (0, 1, 2, 3, 5, 6, 7, 10, 12, 17, 23, 45, 54, 63)


def _lengths(hidden):
    """Count uninterrupted hidden runs for individual anchors, in frames."""
    edges = np.diff(hidden.astype(int), axis=0)
    return [end - start for column in edges.T for start, end in
            zip(np.flatnonzero(column == 1), np.flatnonzero(column == -1))]


class ExpandedSimulationTest(unittest.TestCase):
    def test_plan(self):
        # Check allocations from the recipe without opening the sealed splits.
        seen = set()
        for group, total in (("train", 1536), ("test", 64), ("diverse", 64)):
            plan = list(sim.schedule(group))
            self.assertEqual([j[0] for j in plan], list(range(total)))
            seeds = {j[1] for j in plan}
            self.assertEqual(len(seeds), total)
            self.assertTrue(seeds.isdisjoint(seen))
            seen.update(seeds)
            expected = [160]*4 + [435, 461] if group == "train" else [8]*4 + [16, 16]
            self.assertEqual(Counter(j[2] for j in plan), dict(zip(sim.KINDS, expected)))
        self.assertEqual(list(sim.schedule("test")), list(sim.schedule("paired")))

    @unittest.skipUnless((TRAIN / "clip_0063.npz").is_file(), "Requires the first 64 training clips")
    def test_depth_and_projection(self):
        # Sample all motion, material and obstacle families. Regenerate the
        # objects, then use saved camera positions for a separate depth pass.
        m, d, template = sim.renderer()
        projected, differences, surfaces, obstacles, motions = [], [], set(), set(), set()
        disagreements, recentered = 0, 0
        with mj.Renderer(m, 360, 640) as camera:
            for index in CHECKS:
                with np.load(TRAIN / f"clip_{index:04d}.npz") as archive:
                    rng = np.random.default_rng(np.random.SeedSequence(int(archive["seed"])).spawn(3)[0])
                    surface, obstacle = str(rng.choice(sim.SURFACES)), str(rng.choice(sim.OBSTACLES))
                    self.assertEqual(surface, str(archive["surface"]))
                    self.assertEqual(obstacle, str(archive["obstacle"]))
                    surfaces.add(surface)
                    obstacles.add(obstacle)
                    motions.add(str(archive["kind"]))
                    sim._arrange(m, template, rng, surface, obstacle)
                    f = 180 / np.tan(np.deg2rad(m.cam_fovy[0])/2)
                    k = np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1.]])
                    rgb, small, anchors = archive["rgb"], archive["small"], archive["anchors"]
                    xy, vis, ray = archive["xy"], archive["vis"], archive["ray_z"]
                    self.assertEqual((rgb.shape, rgb.dtype), ((48, 360, 640, 3), np.uint8))
                    self.assertEqual((small.shape, small.dtype), ((48, 126, 224, 3), np.uint8))
                    for i, (eye, axes, cup) in enumerate(zip(archive["eye"], archive["axes"], archive["cup"])):
                        resized = cv2.resize(rgb[i], (224, 126), interpolation=cv2.INTER_AREA)
                        np.testing.assert_array_equal(small[i], resized)
                        m.cam_pos[0] = eye
                        mj.mju_mat2Quat(m.cam_quat[0], axes.ravel())
                        d.mocap_pos[0] = cup
                        mj.mj_forward(m, d)
                        camera.update_scene(d, camera="eye")
                        rotation = np.diag([1., -1., -1.]) @ d.cam_xmat[0].reshape(3, 3).T
                        uv, _ = cv2.projectPoints(anchors, rotation, -rotation @ d.cam_xpos[0], k, None)
                        projected.extend(np.linalg.norm(uv[:, 0] - xy[i], axis=1))
                        camera.enable_depth_rendering()
                        depth = camera.render()
                        camera.disable_depth_rendering()
                        inside = vis[i] != 2
                        u, v = np.rint(xy[i, inside]).astype(int).T
                        differences.extend(abs(depth[v, u] - ray[i, inside]) * 1000)
                        camera.enable_segmentation_rendering()
                        ids = camera.render()[v, u, 0]
                        blocked = ids != m.geom("desk").id
                        for j in np.flatnonzero(blocked != (vis[i, inside] == 1)):
                            disagreements += 1
                            # Move the pixel center onto a subpixel query near
                            # a silhouette and check the corresponding geometry.
                            camera.update_scene(d, camera="eye")
                            du, dv = xy[i, inside][j] - [u[j], v[j]]
                            for sensor in camera.scene.camera:
                                scale = (sensor.frustum_top - sensor.frustum_bottom) / 360
                                sensor.frustum_center += du * scale
                                sensor.frustum_top -= dv * scale
                                sensor.frustum_bottom -= dv * scale
                            geom = camera.render()[v[j], u[j], 0]
                            recentered += int((geom != m.geom("desk").id) != (vis[i, inside][j] == 1))
                        camera.disable_segmentation_rendering()
        self.assertEqual(surfaces, set(sim.SURFACES))
        self.assertEqual(obstacles, set(sim.OBSTACLES))
        self.assertEqual(motions, set(sim.KINDS))
        print("Projection n, max px", len(projected), max(projected))
        print("Depth n, median/p95/max mm", len(differences), np.percentile(differences, [50, 95, 100]))
        print("Nearest pixel and recentered visibility disagreements", disagreements, recentered)
        self.assertLess(max(projected), .001)
        self.assertLess(np.percentile(differences, 95), 2.)
        self.assertLess(disagreements / len(differences), .005)
        self.assertLess(recentered / len(differences), .001)

    @unittest.skipUnless((TRAIN / "clip_1535.npz").is_file(), "Requires all extra training clips")
    def test_archive_labels(self):
        surfaces, obstacles = Counter(), Counter()
        counts = np.zeros(3, dtype=int)
        durations = {1: [], 2: []}
        self.assertEqual(len(list(TRAIN.glob("clip_*.npz"))), 1536)
        for i, seed, kind, slow in sim.schedule("train"):
            path = TRAIN / f"clip_{i:04d}.npz"
            # Check the large arrays' headers without reading 57 GB of color data.
            with ZipFile(path) as z:
                for name, shape in (("rgb", (48, 360, 640, 3)), ("small", (48, 126, 224, 3))):
                    with z.open(name + ".npy") as member:
                        self.assertEqual(np.lib.format.read_magic(member), (1, 0))
                        actual, _, dtype = np.lib.format.read_array_header_1_0(member)
                        self.assertEqual((actual, dtype), (shape, np.uint8))
            with np.load(path) as clip:
                self.assertEqual((int(clip["seed"]), str(clip["kind"])), (seed, kind))
                self.assertEqual((int(clip["fps"]), bool(clip["slow"])), (15, slow))
                self.assertFalse(clip["held_out"])
                surfaces[str(clip["surface"])] += 1
                obstacles[str(clip["obstacle"])] += 1
                xy, vis = clip["xy"], clip["vis"]
                self.assertEqual((xy.shape, xy.dtype), ((48, 4, 2), np.float32))
                self.assertEqual((vis.shape, vis.dtype), ((48, 4), np.uint8))
                self.assertTrue(np.isfinite(xy).all())
                self.assertFalse(vis[[0, -1]].any())
                self.assertEqual((vis == 1).any(), kind == "occlusion")
                self.assertEqual((vis == 2).any(), kind == "out_of_view")
                np.testing.assert_array_equal(vis == 2, ((xy < 0) | (xy > [639, 359])).any(axis=2))
                np.testing.assert_array_equal(vis == 2, np.isnan(clip["ray_z"]))
                self.assertTrue(np.all(clip["anchors"][:, 2] == 0))
                np.testing.assert_allclose(np.linalg.det(clip["axes"]), 1., atol=1e-9)
                left, right = np.triu_indices(4, 1)
                self.assertGreaterEqual(np.linalg.norm(xy[0, left] - xy[0, right], axis=1).min(), 45.)
                counts += np.bincount(vis.ravel(), minlength=3)
                for label in durations:
                    durations[label].extend(_lengths(vis == label))
        print("Training materials and obstacle shapes", dict(surfaces), dict(obstacles))
        print("Training point-frames (visible/occluded/outside)", counts)
        for label, runs in durations.items():
            print("Label, runs, min/median/p95/max frames", label, len(runs),
                  np.percentile(runs, [0, 50, 95, 100]))
        self.assertEqual(set(surfaces), set(sim.SURFACES))
        self.assertEqual(set(obstacles), set(sim.OBSTACLES))


if __name__ == "__main__":
    unittest.main()
