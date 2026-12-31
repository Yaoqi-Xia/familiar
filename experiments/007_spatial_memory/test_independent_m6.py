"""Independent camera, route and output checks for 007-M6."""
import json
import unittest

import numpy as np

if __package__:
    from . import independent_m6 as run
else:
    import independent_m6 as run


class IndependentCameraTest(unittest.TestCase):
    def test_camera_seed_schedule_is_private(self):
        original = run.routes.SIM.SEEDS.copy()
        sim = run.simulator()
        self.assertEqual(run.routes.SIM.SEEDS, original)
        self.assertEqual(sim.SEEDS['long'], run.SEED)
        for name, lo in original.items():
            self.assertFalse(set(range(run.SEED, run.SEED+len(run.SECONDS))) &
                             set(range(lo, lo+sim.COUNTS[name])))

    def test_camera_changes_continuously_without_forced_return(self):
        sim = run.simulator()
        for seed, sec in enumerate(run.SECONDS, run.SEED):
            def path():
                return run.camera(sim, np.random.default_rng([seed, 760]), run.FPS*sec)
            a, b = path(), path()
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)
            _, eye, axes = a
            self.assertEqual(eye.shape, (run.FPS*sec+1, 3))
            self.assertGreater(np.linalg.norm(eye[-1]-eye[0]), .001)
            self.assertLess(np.linalg.norm(np.diff(eye, axis=0), axis=1).max(), .02)
            np.testing.assert_allclose(np.linalg.det(axes), 1., atol=1.e-8)

    @unittest.skipUnless((run.routes.OUT/'independent.json').exists(), 'Run independent_m6.py first')
    def test_paired_routes_reconstruct_from_saved_truth(self):
        log = json.loads((run.routes.OUT/'independent.json').read_text())
        self.assertEqual(log['total_steps'], sum(run.SECONDS)*run.FPS)
        self.assertEqual(len({r['rgb_sha256'] for r in log['scenes']}), len(run.SECONDS))
        for i, sec in enumerate(run.SECONDS):
            meta = log['scenes'][i]
            self.assertGreaterEqual(meta['origin_gap_px'], 18.)
            self.assertLess(meta['max_online_delta_px'], .005)
            n = run.FPS*sec
            same = {}
            for key in run.GROUPS:
                with self.subTest(scene=i, route=key), np.load(
                        run.routes.paths.path(run.OUT/key, i)) as z:
                    self.assertNotIn('rgb', z.files)
                    self.assertEqual(int(z['seed']), run.SEED+i)
                    self.assertEqual(int(z['cluster']), i)
                    self.assertEqual(z['target'].shape, (n+1, 2))
                    self.assertTrue(z['birth_inside'].all() and z['physical'].all())
                    if key != 'free':
                        self.assertTrue(z['safe'].all() and z['inside'].all())
                    for field in ('accept', 'inv'):
                        np.testing.assert_array_equal(z[field], same.setdefault(field, z[field]))
                    world = run.routes.geo.project(z['inv'], z['target'])
                    radius = run.routes.geo.norm(world[1:]-world[0])/float(z['length_m'])
                    np.testing.assert_allclose(radius, z['distance'], atol=1.e-6)
                    if key in ('r6', 'r8'):
                        self.assertAlmostEqual(radius.max(), float(key[1:]))
                    for arm in 'AWBCD':
                        xy = z[arm]
                        self.assertEqual(xy.shape, (n+1, 2))
                        self.assertTrue(np.isfinite(xy).all())
                        np.testing.assert_allclose(xy[0], z['target'][0], atol=.0001, rtol=0.)
                    correction = z['D']-z['A']
                    self.assertLessEqual(run.routes.geo.norm(np.diff(correction, axis=0)).max(),
                                         1.25+1.e-8)


if __name__ == '__main__':
    unittest.main()
