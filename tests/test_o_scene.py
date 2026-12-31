"""007-O simulator labels checked independently of the downstream estimates."""
from importlib import import_module
import unittest
import numpy as np

scene = import_module('experiments.007_spatial_memory.scene_o')


def project(h, xy):
    p = h @ np.r_[xy, 1.]
    return p[:2]/p[2]


class SceneTests(unittest.TestCase):
    def test_scale_and_support(self):
        for index in range(scene.COUNT):
            s = scene.Scene(index)
            self.assertEqual(s.truth(0, [0., 0.]), 1)
            self.assertEqual(s.truth(0, s.goal), int(s.case != 'edge'))
            _, cv, h = s._view(0)
            center = np.r_[s.target[:2], 1.]
            np.testing.assert_allclose(project(h, [0, 0]), s.click)
            np.testing.assert_allclose(project(h, s.target[:2]), [319.5, 179.5])
            self.assertAlmostEqual(np.sqrt(abs(np.linalg.det(h))/(h[2] @ center)**3), 24.)
            self.assertAlmostEqual(np.linalg.norm(cv[:, 2]), 1.)

    def test_projected_depth_and_labels(self):
        with scene.Studio() as studio:
            for i in range(0, scene.COUNT, 32):
                with scene.Scene(i, studio=studio) as s:
                    step = 47
                    f = s.frame(step)
                    self.assertEqual(f['rgb'].shape, (360, 640, 3))
                    self.assertEqual(f['rgb'].dtype, np.uint8)
                    # Backproject independent renderer samples to metric
                    # desk coordinates and compare against analytic footprints.
                    eye, cv, _ = s._view(step)
                    np.testing.assert_allclose(studio.data.cam_xpos[0], eye)
                    np.testing.assert_allclose(studio.data.cam_xmat[0].reshape(3, 3),
                                               cv.T*[1, -1, -1], atol=1.e-7)
                    ys, xs = np.nonzero(f['label'] > 0)
                    ys, xs = ys[::11], xs[::11]
                    px = np.column_stack((xs, ys, np.ones(len(xs))))
                    xyz = px@np.linalg.inv(f['K']).T*f['depth'][ys, xs, None]
                    world = (xyz@cv+eye)/s.length_m
                    label = f['label'][ys, xs]
                    desk = label == 1
                    self.assertGreater(desk.sum(), 5000)
                    self.assertLess(np.max(np.abs(world[desk, 2])), .002)
                    self.assertGreater(np.mean(s.truth(step, world[:, :2]) == label), .99)
                    for prop in s.props:
                        # Project the center of each exposed top to check physical
                        # object placement including compile-time frame aliases.
                        if prop.height < .5 and s.case == 'levels' and prop.height > .25:
                            continue
                        xyz = cv@(np.array([prop.x, prop.y, prop.height])*s.length_m-eye)
                        x, y = np.rint((f['K']@xyz)[:2]/xyz[2]).astype(int)
                        self.assertEqual(f['label'][y, x], prop.label)
                        self.assertLess(abs(f['depth'][y, x]-xyz[2]), .004)

    def test_event_timing_and_camera_loop(self):
        with scene.Studio() as studio:
            with scene.Scene(160, studio=studio) as s:
                for step, label in [(29, 1), (30, 2), (89, 2), (90, 1), (180, 2)]:
                    self.assertEqual(s.truth(step, [3., 0.]), label)
                    self.assertEqual(s.frame(step)['label'].max(), label)
                np.testing.assert_array_equal(s.frame(29)['rgb'], s.frame(90)['rgb'])
                self.assertFalse(np.array_equal(s.frame(0)['rgb'], s.frame(30)['rgb']))
            with scene.Scene(193, studio=studio) as s:
                start = s.frame(0)
                self.assertFalse(np.allclose(start['H'], s.frame(36)['H']))
                np.testing.assert_array_equal(start['rgb'], s.frame(150)['rgb'])
            with scene.Scene(193, studio=studio) as s:
                np.testing.assert_array_equal(start['rgb'], s.frame(0)['rgb'])


if __name__ == '__main__':
    unittest.main()
