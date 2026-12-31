"""007P desk generation, heading convention and counterfactual transition labels."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from math import pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

p = import_module('experiments.007_spatial_memory.scene_p')
features = import_module('experiments.007_spatial_memory.geometry_p')
BOUNDS = (-2., 2., -2., 2.)


class SweptDiskTests(unittest.TestCase):
    def test_pre_turn_body_frame_and_edge(self):
        # Facing left, "right" is desk +y. The new heading takes effect next tick.
        pos, out = p.transition((0., 1.4, pi/2), (.25, 0., -p.TURN), BOUNDS, [])
        np.testing.assert_allclose(pos, [0., 1.5, pi/2-p.TURN], atol=3.e-6)
        np.testing.assert_allclose(out, [.1, 0., -p.TURN, 0., 1.], atol=3.e-6)
        pos, out = p.transition((0., 1.5, pi/2), (.25, 0., p.TURN), BOUNDS, [])
        np.testing.assert_allclose(pos, [0., 1.5, pi/2+p.TURN], atol=1.e-6)
        self.assertEqual(out, (0., 0., p.TURN, 0., 1.))
        pos, out = p.transition((0., 0., pi/2), (0., -.25, 0.), BOUNDS, [])
        np.testing.assert_allclose(pos, [.25, 0., pi/2], atol=1.e-6)
        self.assertEqual(out, (0., -.25, 0., 0., 0.))

    def test_glancing_circle_contact_between_clear_endpoints(self):
        mug = p.Prop(0., 0., .5, .5, 1., True)
        self.assertTrue(p.clear(-.125, .995, mug) and p.clear(.125, .995, mug))
        pos, out = p.transition((-.125, .995, 0.), (.25, 0., 0.), BOUNDS, [mug])
        self.assertAlmostEqual(pos[0], -sqrt(1.-.995**2), places=5)
        self.assertEqual(out[3:], (1., 0.))
        self.assertTrue(p.clear(*pos[:2], mug))

    def test_box_side_and_rounded_corner(self):
        box = p.Prop(0., 0., .5, .4, .2)
        pos, out = p.transition((1.2, 0., 0.), (-.25, 0., 0.), BOUNDS, [box])
        self.assertAlmostEqual(pos[0], 1., places=5)
        self.assertEqual(out[3:], (1., 0.))
        pos, out = p.transition((1., .8, 0.), (-.25, 0., p.TURN), BOUNDS, [box])
        self.assertAlmostEqual(pos[0], .8, places=5)
        self.assertEqual(out[2:], (p.TURN, 1., 0.))
        # Rotation in place or retreating on contact must remain possible.
        for u in [(0., 0., p.TURN), (.25, 0., 0.)]:
            _, out = p.transition((1., 0., 0.), u, BOUNDS, [box])
            self.assertEqual(out, (*u, 0., 0.))


class SceneTests(unittest.TestCase):
    def test_seeds_layout_support_and_calibration(self):
        used = set(range(907000, 907256))
        for split, count in p.LIMIT.items():
            for i in range(count):
                scene = p.SceneP(split, i)
                self.assertNotIn(scene.seed, used)
                used.add(scene.seed)
                x0, x1, y0, y1 = scene.bounds
                self.assertTrue(x0 < -.5 and x1 > .5 and y0 < -.5 and y1 > .5)
                for prop in scene.props:
                    self.assertTrue(p.clear(0., 0., prop))
                    self.assertTrue(x0 < prop.x-prop.rx and prop.x+prop.rx < x1)
                    self.assertTrue(y0 < prop.y-prop.ry and prop.y+prop.ry < y1)
                h = scene._view(0)[2]
                np.testing.assert_allclose(scene.click, h[:2, 2])
                self.assertEqual(scene.frame_index.shape, (49,))
                self.assertEqual(len(np.unique(scene.frame_index)),
                                 {'camera': 6, 'dynamic': 2}.get(scene.case, 1))

    def test_trajectories_and_branches(self):
        for i in range(len(p.CASES)):
            scene = p.SceneP('train', i)
            data = p.samples(scene)
            self.assertEqual(data['pos'].shape, (4, 49, 3))
            self.assertEqual(data['action'].shape, (4, 48, 3))
            self.assertEqual(data['outcome'].shape, (4, 48, 5))
            self.assertEqual(data['branch_action'].shape, (8, 9, 3))
            self.assertEqual(data['branch_outcome'].shape, (8, 9, 5))
            self.assertEqual(len(np.unique(data['branch_index'], axis=0)), 8)
            for name in ('action', 'branch_action'):
                self.assertLessEqual(np.linalg.norm(data[name][..., :2], axis=-1).max(), .250001)
                self.assertLessEqual(abs(data[name][..., 2]).max(), p.TURN+1.e-6)
            for t in range(49):
                for x, y, _ in data['pos'][:, t]:
                    for prop in scene.visible_props(t):
                        self.assertTrue(p.clear(float(x), float(y), prop))
            for j, (trajectory, step) in enumerate(data['branch_index']):
                pre = data['pos'][trajectory, step]
                for command, label in zip(data['branch_action'][j], data['branch_outcome'][j]):
                    _, out = p.transition(pre, command, scene.bounds, scene.visible_props(step))
                    np.testing.assert_allclose(label, out, atol=5.e-6)
            next_state = data['pos'][:, 1:]
            old = data['pos'][:, :-1]
            x, y, turn = np.moveaxis(data['outcome'][..., :3], -1, 0)
            c, s = np.cos(old[..., 2]), np.sin(old[..., 2])
            delta = np.stack([c*x-s*y, s*x+c*y, turn], axis=-1)
            np.testing.assert_allclose(next_state-old, delta, atol=1.e-6)

    def test_dynamic_schedule_and_reproducibility(self):
        i = p.CASES.index('dynamic')
        scene = p.SceneP('test', i)
        prop = scene.props[0]
        for step in (0, 11, 12, 31, 32, 48):
            active = 12 <= step < 32
            self.assertEqual(bool(scene.visible_props(step)), active)
            self.assertEqual(scene.truth(step, [prop.x, prop.y]), prop.label if active else 1)
        a, b = p.samples(scene), p.samples(p.SceneP('test', i))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_camera_and_dynamic_rgb_reuse(self):
        generate = import_module('experiments.007_spatial_memory.generate_p')
        with generate.Studio() as studio:
            for case, count in [('plane', 1), ('dynamic', 2), ('camera', 6)]:
                tracker = Mock()
                tracker.matrix.return_value = np.eye(3)
                with p.SceneP('val', p.CASES.index(case), studio) as scene:
                    record = generate.record(scene, tracker)
                self.assertEqual(record['rgb'].shape, (count, 360, 640, 3))
                self.assertEqual(record['rgb'].dtype, np.uint8)
                self.assertEqual(record['H_true'].shape, (count, 3, 3))
                np.testing.assert_array_equal(record['H'], np.stack([np.eye(3)]*count))
                self.assertEqual(tracker.reset.call_count, 1)
                pixels, click, timestamp = tracker.reset.call_args.args
                np.testing.assert_array_equal(pixels, record['rgb'][0])
                np.testing.assert_array_equal(click, scene.click)
                self.assertEqual(timestamp, 0.)
                self.assertEqual(tracker.observe.call_count, count-1)
                if case == 'dynamic':
                    np.testing.assert_array_equal(record['H_true'][0], record['H_true'][1])
                    change = np.abs(record['rgb'][0].astype(float)-record['rgb'][1])
                    self.assertGreater(np.sum(change > 30.), 100)
                if case == 'camera':
                    self.assertFalse(np.allclose(record['H_true'][0], record['H_true'][1]))


class ContinuousFeatureTests(unittest.TestCase):
    def setUp(self):
        self.chart = np.array([[24., 0., 319.5], [0., -24., 179.5], [0., 0., 1.]])
        self.obs = Mock()
        self.obs.K = np.array([[480., 0., 319.5], [0., 480., 179.5], [0., 0., 1.]])
        self.obs.depth = np.ones((360, 640), np.float32)
        self.obs.normal = np.zeros((360, 640, 3), np.float32)
        self.obs.normal[..., 2] = -1

    def test_signed_height_and_tilt_are_continuous(self):
        self.obs.depth[22:40, 30:50] = .95
        self.obs.normal[30, 40] = [1., 0., 0.]
        self.obs.depth[60:80, 30:50] = 1.05
        self.obs.depth[0, 0] = np.nan
        result = features.channels(self.obs, self.chart)
        self.assertEqual(result.shape, (360, 640, 4))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0, 0])
        np.testing.assert_allclose(result[30, 40], [191, 255, 255, 1], atol=1)
        np.testing.assert_allclose(result[70, 40], [64, 0, 255, 1], atol=1)
        np.testing.assert_allclose(result[180, 320], [128, 0, 255, 1], atol=1)
        self.assertLess(result[22, 40, 2], result[30, 40, 2])
        self.obs.depth.fill(np.nan)
        self.assertFalse(features.channels(self.obs, self.chart).any())

    def test_cache_needs_only_rgb_and_estimate(self):
        engine = Mock()
        engine.infer.return_value = self.obs
        with TemporaryDirectory() as directory, ThreadPoolExecutor(1) as pool:
            path = Path(directory) / 'scene.npz'
            dest = path.with_suffix('.npy')
            np.savez(path, rgb=np.zeros((1, 360, 640, 3), np.uint8), H=self.chart[None])
            with self.assertRaisesRegex(RuntimeError,'capped'):
                features.process(engine, pool, path, dest, remaining=100)
            self.assertFalse(dest.exists())
            engine.infer.assert_not_called()
            for _ in range(2):
                valid = features.process(engine, pool, path, dest)
                np.testing.assert_equal(valid, [1.])
            self.assertEqual(engine.infer.call_count, 1)
            self.assertEqual(np.load(dest).shape, (1, 360, 640, 4))


if __name__ == '__main__':
    unittest.main()
