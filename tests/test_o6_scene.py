"""Independent camera, projection and phase checks for 007-O6."""
from importlib import import_module
import unittest
import numpy as np

scene = import_module('experiments.007_spatial_memory.scene_o6')


class PerspectiveSceneTests(unittest.TestCase):
    def test_camera_path(self):
        for index in range(scene.COUNT):
            s = scene.Scene6(index)
            self.assertEqual(s.truth(0, [0., 0.]), 1)
            eye, cv, h = s._view(0)
            np.testing.assert_allclose(cv[0], [1., 0., 0.])
            np.testing.assert_allclose(h[:2, 2], s.click)
            self.assertAlmostEqual(np.sqrt(abs(np.linalg.det(h)) /
                                           (h[2] @ np.r_[s.target[:2], 1.])**3), 24.)
            near, cv_near, _ = s._view(33)
            self.assertGreater((cv @ eye)[2]/(cv_near @ near)[2], 1.55)
            np.testing.assert_allclose(s._view(43)[0], near)
            np.testing.assert_allclose(s._view(179)[2], h, atol=1.e-8)
            for step, pitch in ((86, 75), (116, 27), (150, 42)):
                _, camera, _ = s._view(step)
                self.assertAlmostEqual(np.degrees(np.arcsin(-camera[2, 2])), pitch)
            self.assertAlmostEqual(np.degrees(np.arccos(camera[0, 0])), 35.)

    def test_rendered_pose_and_return(self):
        with scene.Studio() as studio:
            for index in (0, 1):
                with scene.Scene6(index, studio) as s:
                    start = s.frame(0)
                    for step, phase in ((35, 'near'), (150, 'side'), (179, 'return')):
                        f = s.frame(step)
                        self.assertEqual(f['phase'], phase)
                        np.testing.assert_allclose(studio.data.cam_xpos[0], f['eye_l']*s.length_m)
                        np.testing.assert_allclose(studio.data.cam_xmat[0].reshape(3, 3),
                                                   f['cv'].T*[1., -1., -1.], atol=1.e-7)
                        self.assertEqual(len(s._cache), 0)
                        u, v = np.rint(f['H'][:2, 2]).astype(int)
                        self.assertEqual(f['label'][v, u], 1)
                        self.assertAlmostEqual(f['depth'][v, u],
                                               -(f['cv'] @ f['eye_l'])[2]*s.length_m, delta=.004)
                    np.testing.assert_array_equal(f['rgb'], start['rgb'])
