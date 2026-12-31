"""Geometry and dataset checks for the 007-A MuJoCo pilot."""

import os
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

if __package__:
    from . import scene
else:
    import scene


PILOT = Path(os.environ.get(
    "FAMILIAR_007_PILOT",
    Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "pilot_a",
))


def marker_errors(clip):
    """Re-render isolated physical spheres using the stored poses only.

    Silhouette centroids of small spheres approximate their projected centers.
    This checks image orientation, camera conventions and the pixel origin
    without running the projection function or modifying the RGB sequences.
    """
    fovy = np.rad2deg(2 * np.arctan(180 / float(clip["focal"])))
    spheres = "".join(
        f'<geom type="sphere" size=".010" pos="{x} {y} {z}"/>'
        for x, y, z in clip["anchors"]
    )
    model = mj.MjModel.from_xml_string(
        f'<mujoco><visual><global offwidth="640" offheight="360"/></visual>'
        f'<worldbody><camera name="qa" fovy="{fovy}"/>{spheres}</worldbody></mujoco>'
    )
    data = mj.MjData(model)
    errors = []
    with mj.Renderer(model, 360, 640) as renderer:
        renderer.enable_segmentation_rendering()
        for i in (0, 12, 24, 36, 47):
            model.cam_pos[0] = clip["eye"][i]
            mj.mju_mat2Quat(model.cam_quat[0], clip["axes"][i].ravel())
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera="qa")
            ids = renderer.render()[..., 0]
            for j, (u, v) in enumerate(clip["xy"][i]):
                if min(u, v, 639-u, 359-v) < 12:
                    continue
                y, x = np.nonzero(ids == j)
                if not x.size:
                    raise AssertionError(f"Missing QA sphere {j} at frame {i}")
                errors.append(np.hypot(x.mean() - u, y.mean() - v))
    return np.array(errors)


class SceneTest(unittest.TestCase):
    def test_motion(self):
        for kind in set(scene.KINDS):
            poses = list(scene._motion(np.random.default_rng(129), kind))
            self.assertEqual(len(poses), 48)
            eyes, axes, _ = map(np.array, zip(*poses))
            np.testing.assert_allclose(np.linalg.det(axes), 1, atol=1e-9)
            self.assertLess(np.max(np.abs(axes.transpose(0, 2, 1) @ axes - np.eye(3))), 1e-9)
            self.assertGreater(max(np.ptp(eyes, axis=0).max(), np.ptp(axes, axis=0).max()), .05)

    def test_occlusion_and_raster(self):
        clip = scene._clip(scene.FIRST_SEED + 4, "occlusion")
        self.assertFalse(clip["vis"][[0, -1]].any())
        self.assertGreater((clip["vis"] == 1).sum(), 5)
        self.assertLess(max(marker_errors(clip)), .5)
        np.testing.assert_array_equal(clip["vis"] == 1, clip["pixel_z"] < clip["target_z"] - .005)

    @unittest.skipUnless(PILOT.is_dir(), "Generate the optional 20-clip pilot first")
    def test_saved_pilot(self):
        counts = np.zeros(3, dtype=int)
        centers, depth_errors, steps = [], [], []
        self.assertEqual(len(list(PILOT.glob("clip_*.npz"))), 20)
        for index, kind in enumerate(scene.KINDS):
            with self.subTest(index=index), np.load(PILOT / f"clip_{index:02d}.npz") as clip:
                self.assertEqual(int(clip["seed"]), scene.FIRST_SEED + index)
                self.assertEqual(str(clip["kind"]), kind)
                self.assertEqual(int(clip["fps"]), 15)
                rgb, xy, vis = clip["rgb"], clip["xy"], clip["vis"]
                self.assertEqual((rgb.shape, rgb.dtype), ((48, 360, 640, 3), np.uint8))
                self.assertEqual((xy.shape, xy.dtype), ((48, 4, 2), np.float32))
                self.assertEqual(vis.shape, (48, 4))
                self.assertTrue(np.all(np.isfinite(xy)))
                self.assertFalse(vis[[0, -1]].any())
                self.assertGreater(np.ptp(xy, axis=0).max(), 20)
                self.assertFalse(np.array_equal(rgb[0], rgb[24]))
                self.assertTrue(np.all(clip["anchors"][:, 2] == 0))
                self.assertGreater(np.min([np.linalg.norm(p-q) for p, q in
                                           zip(xy[0], np.roll(xy[0], 1, axis=0))]), 50)
                outside = ((xy < 0) | (xy > [639, 359])).any(axis=-1)
                np.testing.assert_array_equal(outside, vis == 2)
                np.testing.assert_array_equal(clip["pixel_z"] < clip["target_z"] - .005, vis == 1)
                self.assertEqual(np.any(vis == 1), kind == "occlusion")
                self.assertEqual(np.any(vis == 2), kind == "out_of_view")
                counts += np.bincount(vis.ravel(), minlength=3)
                error = np.abs(clip["pixel_z"] - clip["ray_z"])[~outside]
                self.assertLess(np.max(error), .005)
                centers.extend(marker_errors(clip))
                depth_errors.extend(error * 1000)
                steps.extend(np.linalg.norm(np.diff(xy, axis=0), axis=-1).ravel())
        print("Visibility counts:", counts)
        for name, sample in [("Sphere centroid (px)", centers), ("Ray vs pixel (mm)", depth_errors),
                             ("Projected step (px)", steps)]:
            print(f"{name}, n={len(sample)}, median/p95/max:", np.percentile(sample, [50, 95, 100]))
        self.assertLess(max(centers), .5)


if __name__ == "__main__":
    unittest.main()
