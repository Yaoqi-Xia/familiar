"""Schedule and independent camera / raster checks for train and validation."""

from collections import Counter
from pathlib import Path
import unittest

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene
else:
    import scene


DATA = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "data_c"


class FullSimulationTest(unittest.TestCase):
    def test_schedule(self):
        jobs = list(scene.full_schedule())
        self.assertEqual(Counter(j[0] for j in jobs), dict(train=512, val=64, test=64))
        self.assertEqual(len({j[2] for j in jobs}), 640)
        self.assertTrue(all(j[4] and j[3] in scene.KINDS[:3] for j in jobs[:128]))
        for split in ("val", "test"):
            self.assertEqual([i for name, i, *_, hold in jobs if split == name and hold],
                             list(range(48, 64)))

    @unittest.skipUnless((DATA / "val" / "clip_0063.npz").exists(), "Needs the validation split")
    def test_rendered_geometry(self):
        # Never open the test split. Pick explicit clips from all six kinds and
        # both surface families. Rebuild the camera from the saved extrinsics.
        selected = {"train": [0, 63, 127], "val": [0, 2, 4, 13, 48, 55, 56, 63]}
        model = scene._model(np.random.default_rng(731))
        model.vis.quality.offsamples = 0
        model.vis.quality.shadowsize = 512
        original = model.geom_pos.copy()
        data = mj.MjData(model)
        proj_errors, depth_errors, edge_errors = [], [], []
        rgb_errors, outlier_rates = [], []
        with mj.Renderer(model, 360, 640) as camera:
            for split, indices in selected.items():
                for index in indices:
                    with np.load(DATA / split / f"clip_{index:04d}.npz") as clip:
                        rng = np.random.default_rng(np.random.SeedSequence(int(clip["seed"])).spawn(1)[0])
                        scene._layout(model, original, rng, bool(clip["held_out"]))
                        mj.mjr_uploadTexture(model, camera._mjr_context, 0)
                        frames, small = clip["rgb"], clip["small"]
                        self.assertEqual(frames.shape, (48, 360, 640, 3))
                        self.assertEqual(small.shape, (48, 126, 224, 3))
                        self.assertEqual(small.dtype, np.uint8)
                        focal = 180 / np.tan(np.deg2rad(model.cam_fovy[0]) / 2)
                        k = np.array([[focal, 0, 319.5], [0, focal, 179.5], [0, 0, 1.]])
                        xy, vis = clip["xy"], clip["vis"]
                        anchors, ray, target = clip["anchors"], clip["ray_z"], clip["target_z"]
                        self.assertFalse(vis[[0, -1]].any())
                        for i, (eye, axes, cup) in enumerate(zip(clip["eye"], clip["axes"], clip["cup"])):
                            model.cam_pos[0] = eye
                            mj.mju_mat2Quat(model.cam_quat[0], axes.ravel())
                            data.mocap_pos[0] = cup
                            mj.mj_forward(model, data)
                            camera.update_scene(data, camera="eye")
                            # On hybrid laptops importing torch can switch OpenGL
                            # adapters. Allow small shading and sparse edge changes,
                            # but keep the archived RGB-to-small check bit exact.
                            if i in (0, 24, 47):
                                delta = cv2.absdiff(camera.render(), frames[i])
                                rgb_errors.append(delta.mean())
                                outlier_rates.append((delta > 16).mean())
                                location = f"{split} clip {index}, frame {i}"
                                self.assertLess(rgb_errors[-1], 2., location)
                                self.assertLess(outlier_rates[-1], .0001, location)
                                resized = cv2.resize(frames[i], (224, 126), interpolation=cv2.INTER_AREA)
                                np.testing.assert_array_equal(resized, small[i])
                            rotation = np.diag([1., -1., -1.]) @ data.cam_xmat[0].reshape(3, 3).T
                            points, _ = cv2.projectPoints(anchors, rotation, -rotation @ data.cam_xpos[0], k, None)
                            proj_errors.extend(np.linalg.norm(points[:, 0] - xy[i], axis=1))
                            camera.enable_depth_rendering()
                            depth = camera.render()
                            camera.disable_depth_rendering()
                            inside = vis[i] != 2
                            u, v = np.rint(xy[i, inside]).astype(int).T
                            hit_z = depth[v, u]
                            depth_errors.extend(abs(hit_z - ray[i, inside]) * 1000)
                            blocked = hit_z < target[i, inside] - .005
                            for j in np.flatnonzero(blocked != (vis[i, inside] == 1)):
                                # At a silhouette, the nearest pixel may hit a different
                                # surface. Center that exact query on a pixel and retry.
                                camera.update_scene(data, camera="eye")
                                du, dv = xy[i, inside][j] - [u[j], v[j]]
                                for sensor in camera.scene.camera:
                                    scale = (sensor.frustum_top - sensor.frustum_bottom) / 360
                                    sensor.frustum_center += du * scale
                                    sensor.frustum_top -= dv * scale
                                    sensor.frustum_bottom -= dv * scale
                                camera.enable_depth_rendering()
                                check = camera.render()[v[j], u[j]]
                                camera.disable_depth_rendering()
                                edge_errors.append(abs(check - ray[i, inside][j]) * 1000)
                                # The 5 mm depth threshold cannot resolve contact at
                                # the cup base. Check the rendered geometry ID there.
                                camera.enable_segmentation_rendering()
                                geom_id = camera.render()[v[j], u[j], 0]
                                camera.disable_segmentation_rendering()
                                self.assertEqual(geom_id != model.geom("desk").id, vis[i, inside][j] == 1)
        print("RGB frames", len(rgb_errors), "mean/max frame MAE", np.mean(rgb_errors),
              max(rgb_errors), "max fraction above 16", max(outlier_rates))
        print("OpenCV projections", len(proj_errors), "max px", max(proj_errors))
        print("Rendered depth", len(depth_errors), "median/p95/max mm",
              np.percentile(depth_errors, [50, 95, 100]), "visibility disagreements", len(edge_errors))
        print("Recentered edge errors (mm)", edge_errors)
        self.assertLess(max(proj_errors), .001)
        self.assertLess(np.percentile(depth_errors, 95), 2.)
        self.assertLess(len(edge_errors) / len(depth_errors), .005)
        self.assertLess(max(edge_errors, default=0), 1.)


if __name__ == "__main__":
    unittest.main()
