"""Check the joint motion simulator, all matched labels and replay determinism."""

import unittest
from collections import Counter
from zipfile import ZipFile

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_g as g
else:
    import scene_g as g


def read_labels(path):
    with np.load(path) as f:
        result = {k: f[k] for k in f.files if k != "rgb"}
    for key in ("seed", "camera", "kind", "special", "surface", "obstacle"):
        result[key] = result[key].item()
    with ZipFile(path) as z:
        with z.open("rgb.npy") as f:
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            if version != (1, 0) or dtype != np.uint8 or fortran:
                raise ValueError(f"Invalid RGB header at {path}")
            if z.getinfo("rgb.npy").file_size != f.tell()+np.prod(shape):
                raise ValueError(f"Truncated RGB entry at {path}")
            result["shape"] = shape
    return result


class JointSceneTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_schedule(self):
        unique = set()
        for split, size in g.COUNTS.items():
            schedule = list(g.schedule(split))
            self.assertEqual(schedule, list(g.schedule(split)))
            self.assertEqual([s[0] for s in schedule], list(range(size)))
            for _, seed, _, _, _ in schedule:
                self.assertNotIn(seed, unique)
                unique.add(seed)
            self.assertEqual(set(row[2] for row in schedule), set(g.CAMERAS))
            self.assertEqual(set(row[3] for row in schedule), set(g.KINDS))
            count = Counter(row[4] for row in schedule)
            for name in ("cancel", "aligned", "opposite"):
                self.assertEqual(count[name], size//32)
            self.assertEqual(count["hold"], size//16)
            self.assertEqual(count["loop"], size//16)

    def test_pose_and_visibility(self):
        m, d, template = g.sim.renderer()
        g.layout(m, d, template, 881000)
        pose = g.paths(m, d, 881000, "approach", "stop_go", "ordinary", 96)
        for t in (0, 41, 96):
            eye = pose["eye"][t]
            axes = g.camera_axes(*pose["angles"][t])
            g.pose_camera(m, d, eye, axes)
            np.testing.assert_allclose(d.cam_xmat[0].reshape(3, 3), pose["axes"][t], atol=1.e-12)
            H = g.matrices(eye, axes, pose["focal"])
            np.testing.assert_allclose(H, pose["H"][t], atol=1.e-12)
            self.assertTrue(g.valid_pose(m, d, eye, axes, pose["focal"], pose["world"][t]))
            self.assertFalse(g.valid_pose(m, d, eye, axes, pose["focal"], [2., 3.]))

    def check_trial(self, clip):
        xy, a, world = (clip[k] for k in ("xy", "actions", "world"))
        eye, axes = clip["eye"], clip["axes"]
        n = len(a)+1
        self.assertEqual(clip["shape"], (n, 360, 640, 3))
        self.assertEqual((clip["fps"], clip["step_m"], clip["radius_m"]), (15, .01, .025))
        self.assertEqual((a.shape, a.dtype), ((n-1, 2), np.float32))
        self.assertEqual((xy.shape, xy.dtype), ((4, n, 2), np.float32))
        self.assertLessEqual(np.linalg.norm(a, axis=-1).max(), 1.000001)
        np.testing.assert_allclose(np.diff(world, axis=0), a*.01, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(xy[:, 0], np.broadcast_to(xy[0, 0], (4, 2)), atol=.0001)
        self.assertTrue(((xy > 3.) & (xy < [636, 356])).all())
        self.assertEqual(np.ptp(xy[0], axis=0).max(), 0.)
        np.testing.assert_allclose(axes.transpose(0, 2, 1)@axes,
                                   np.broadcast_to(np.eye(3), (n, 3, 3)), atol=1.e-12)
        for j in range(4):
            # Independent backprojection with the physical camera axes.
            q = (xy[j] - [319.5, 179.5])/[clip["focal"], -clip["focal"]]
            rays = np.column_stack((q, -np.ones(n)))
            if j%2 == 0:
                pos, rot = eye[:1], axes[:1]
            else:
                pos, rot = eye, axes
            rays = (rot @ rays[..., None])[..., 0]
            desk = pos - rays*pos[:, 2:]/rays[:, 2:]
            target = np.broadcast_to(world[0], world.shape) if j < 2 else world
            np.testing.assert_allclose(desk[:, :2], target, atol=1.e-6, rtol=0)
        if clip["camera"] in ("roll", "yaw", "pitch"):
            self.assertEqual(np.ptp(eye, axis=0).max(), 0.)
        if clip["camera"] in ("translation", "approach"):
            self.assertEqual(np.ptp(axes, axis=0).max(), 0.)
        if clip["kind"] == "still":
            np.testing.assert_array_equal(xy[3], xy[1])
            np.testing.assert_array_equal(xy[2], xy[0])
        peak_camera = np.linalg.norm(xy[1]-xy[0], axis=-1).max()
        peak_body = np.linalg.norm(xy[2]-xy[0], axis=-1).max()
        peak_both = np.linalg.norm(xy[3]-xy[0], axis=-1).max()
        self.assertGreater(peak_camera, 6.99)
        if clip["kind"] != "still":
            self.assertGreater(peak_body, 17.99)
        if clip["special"] == "loop":
            np.testing.assert_allclose(xy[3, -1], xy[0, 0], atol=1.e-4, rtol=0)
        if clip["special"] == "hold":
            self.assertFalse(a[-30:].any())
            self.assertGreater(np.ptp(xy[3, -30:], axis=0).max(), .1)
        if clip["special"] == "cancel":
            self.assertLess(peak_both, .04*peak_body)
        if clip["special"] == "aligned":
            self.assertLess(peak_both, peak_body)
        if clip["special"] == "opposite":
            self.assertGreater(peak_both, peak_body)

    def test_generated_archives(self):
        seen = 0
        for split, count in g.COUNTS.items():
            files = sorted((g.DEFAULT / split).glob("group_*.npz"))
            if len(files) != count:
                self.skipTest(f"Requires all {split} clips")
            for i, seed, cam, kind, special in g.schedule(split):
                with self.subTest(split=split, i=i):
                    clip = read_labels(files[i])
                    self.assertEqual((clip["seed"], clip["camera"], clip["kind"], clip["special"]),
                                     (seed, cam, kind, special))
                    self.assertEqual(clip["shape"][0], 451 if split == "long" else 97)
                    self.check_trial(clip)
                    seen += len(clip["xy"][0])
        print("Checked matched labels", seen*4)

    @unittest.skipUnless((g.DEFAULT / "val" / "group_0063.npz").is_file(),
                         "Requires the 64 validation groups")
    def test_independent_raster(self):
        """Independently render a small calibration sphere at each labeled contact."""
        m = mj.MjModel.from_xml_string("""
          <mujoco>
            <statistic extent="2"/>
            <visual><global offwidth="640" offheight="360"/></visual>
            <worldbody>
              <camera name="check"/>
              <body mocap="true"><geom type="sphere" size=".01"/></body>
            </worldbody>
          </mujoco>""")
        d = mj.MjData(m)
        errors = []
        with mj.Renderer(m, 360, 640) as camera:
            camera.enable_segmentation_rendering()
            for i in range(0, 64, 4):
                clip = read_labels(g.DEFAULT / "val" / f"group_{i:04d}.npz")
                m.cam_fovy[0] = np.rad2deg(2*np.arctan(180/clip["focal"]))
                for t in (0, 24, 48, 72, 96):
                    for j in range(4):
                        cam_t = t if j%2 else 0
                        body_t = t if j >= 2 else 0
                        m.cam_pos[0] = clip["eye"][cam_t]
                        mj.mju_mat2Quat(m.cam_quat[0], clip["axes"][cam_t].ravel())
                        d.mocap_pos[0, :2] = clip["world"][body_t]
                        mj.mj_forward(m, d)
                        camera.update_scene(d, camera="check")
                        y, x = np.nonzero(camera.render()[..., 0] == 0)
                        self.assertTrue(len(x), (i, j, t))
                        errors.append(np.linalg.norm(clip["xy"][j, t]-[x.mean(), y.mean()]))
        print("Contact raster checks", len(errors), "median/p95/max px",
              np.percentile(errors, [50, 95, 100]))
        self.assertLess(max(errors), .5)

    def test_reconstruct(self):
        m, d, template = g.sim.renderer()
        with mj.Renderer(m, 360, 640) as camera:
            for split, i in (("train", 0), ("val", 5), ("train", 321), ("val", 33)):
                path = g.DEFAULT / split / f"group_{i:04d}.npz"
                if not path.exists():
                    self.skipTest(f"Missing {path}")
                clip = read_labels(path)
                seed = int(clip["seed"])
                surface, obstacle = g.layout(m, d, template, seed)
                self.assertEqual((surface, obstacle), (clip["surface"], clip["obstacle"]))
                labels = g.paths(m, d, seed, clip["camera"], clip["kind"], clip["special"], 96)
                for key in labels:
                    np.testing.assert_allclose(clip[key], labels[key], rtol=0, atol=1.e-6)
                effects = g.sensor_effects(seed)
                mj.mjr_uploadTexture(m, camera._mjr_context, 0)
                with np.load(path) as f:
                    rgb = f["rgb"]
                for t in range(97):
                    if t not in (0, 36, 66, 96):
                        effects[0].integers(0, 256, (360, 640), dtype=np.uint8)
                        continue
                    g.pose_camera(m, d, labels["eye"][t], labels["axes"][t])
                    camera.update_scene(d, camera="eye")
                    image = camera.render()
                    g.apply_sensor(image, effects, t, 96)
                    np.testing.assert_array_equal(rgb[t], image)


if __name__ == "__main__":
    unittest.main()
