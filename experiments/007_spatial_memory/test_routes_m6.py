"""Independent checks on the 007-M6 radial schedule and exported commands."""
import json
import unittest

import numpy as np

if __package__:
    from . import routes_m6 as routes
else:
    import routes_m6 as routes


class ScheduleTest(unittest.TestCase):
    def test_timing_and_symmetry(self):
        a = routes.progress(450)
        self.assertEqual(len(a), 451)
        np.testing.assert_array_equal(a[:226], a[225:])
        np.testing.assert_array_equal(a[:91], a[215:124:-1])
        np.testing.assert_array_equal(a[90:126], np.ones(36))
        np.testing.assert_array_equal(a[215:226], np.zeros(11))
        self.assertTrue((np.diff(a[:91])>0).all())
        self.assertAlmostEqual(np.diff(a).max(), 1/81)
        with self.assertRaises(ValueError):
            routes.progress(224)

    def test_visible_limit_matches_camera_check(self):
        n = 226
        cam = (np.tile([0., 0., 1.], (n, 1)), np.tile(np.eye(3), (n, 1, 1)), 320.)
        start = np.zeros(2)
        phase = routes.progress(n-1)
        r = .025
        for direction in np.eye(2):
            distance, = routes.view_limits(cam, start, r, phase, direction[None])
            for delta, fits in ((0., True), (.0001, False)):
                points = (distance+delta)*phase[:, None]*direction
                result = routes.audit.camera_check(points, r, *cam)[2]
                self.assertEqual(result.all(), fits)


@unittest.skipUnless((routes.OUT/'routes.json').exists(), 'Run routes_m6.py to audit the archives')
class ExportedTest(unittest.TestCase):
    def test_every_route_from_commands(self):
        summary = json.loads((routes.OUT/'routes.json').read_text())
        expected = [j for j in range(48) if j%16 < 11]
        self.assertEqual(summary['ids'], expected)
        m, d, template = routes.SIM.g.sim.renderer()
        total = 0
        for i in expected:
            scene = routes.load(m, d, template, i)
            start = scene['start']
            h = scene['H']
            unit = .01*routes.geo.DISPLAY/routes.geo.center_scale(routes.geo.coefficients(h[0]))
            heading = None
            for key in routes.GROUPS:
                with self.subTest(i=i, group=key), np.load(
                        routes.paths.path(routes.OUT/'routes'/key, i)) as row:
                    self.assertEqual(int(row['seed']), scene['seed'])
                    cmd = row['commands']
                    self.assertEqual(cmd.shape, (len(h)-1, 2))
                    total += len(cmd)
                    displacement = np.vstack((np.zeros(2), cmd.cumsum(0)))
                    np.testing.assert_allclose(displacement[::225], 0., atol=1.e-10)
                    distance = routes.geo.norm(displacement[1:])
                    np.testing.assert_allclose(distance, row['distance'], atol=1.e-10)
                    if key != 'free':
                        if heading is None:
                            heading = row['direction']
                        np.testing.assert_array_equal(row['direction'], heading)
                        self.assertTrue(row['safe'].all())
                    if key.startswith('r'):
                        self.assertAlmostEqual(float(distance.max()), float(key[1:]))
                    else:
                        self.assertGreater(distance.max(), 8.)
                    world = start+unit*displacement
                    expected_xy = routes.geo.project(h, world)
                    np.testing.assert_allclose(row['target'], expected_xy, rtol=0., atol=1.e-6)
                    np.testing.assert_array_equal(row['inside'], routes.visible(expected_xy[1:]))
                    xy, masks = routes.audit.check(m, d, world, unit, scene['camera'], scene['mocap'])
                    np.testing.assert_allclose(xy, row['target'], rtol=0., atol=1.e-6)
                    for k in ('desk', 'props', 'ray'):
                        self.assertTrue(masks[k].all(), k)
                    np.testing.assert_array_equal(masks['frame'][1:], row['safe'])
        self.assertEqual(total, 5*34650)


if __name__ == '__main__':
    unittest.main()
