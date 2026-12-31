"""Algebraic tests and independent archive checks for 007-I."""
import json
import unittest

import numpy as np
import torch

if __package__:
    from . import data_h, replay_i, runtime_h, scale_i as geo, score_i, tracks_h as paths
else:
    import data_h, replay_i, runtime_h, scale_i as geo, score_i, tracks_h as paths


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.m = np.array([4.3, .4, -.001, -.2, -3.1, .006])
        self.h = geo.projection(self.m)

    def test_centered_coefficients(self):
        h_m = self.h @ np.array([[100, 0, 28], [0, 100, -11], [0, 0, 1.]])
        np.testing.assert_allclose(geo.coefficients(4 * h_m), self.m, atol=1.e-12)
        self.assertAlmostEqual(geo.center_scale(self.m), geo.local_scale(self.h, np.zeros(2)))

    def test_scalar_preserves_perspective_and_click(self):
        click = np.array([123., 285.])
        x = geo.project(np.linalg.inv(self.h), click)
        d = np.array([[0., 0.], [10., -13.], [-28., 45.]])
        for factor in (.75, 1., 1.2, 5.):
            h = geo.projection(self.m * factor)
            shift = geo.project(np.linalg.inv(h), click)
            np.testing.assert_allclose(geo.project(h, shift + d), geo.project(self.h, x + factor*d))
            np.testing.assert_allclose(geo.project(h, shift), click)

    def test_click_does_not_define_the_shared_unit(self):
        a = np.array([[.2, .1], [.14, 0]])
        converted, length = geo.convert(a, self.m)
        np.testing.assert_allclose(converted / length, a)
        self.assertAlmostEqual(length * geo.center_scale(self.m), 24.)
        first, second = geo.CENTER + [0., 65.], geo.CENTER - [0., 65.]
        self.assertFalse(np.allclose(geo.at_click(a, self.m, first), geo.at_click(a, self.m, second)))
        np.testing.assert_allclose(geo.at_click(a, self.m, geo.CENTER), converted)

    def test_shared_virtual_space_is_invariant_to_metric_gauge(self):
        a = np.array([[.1, 0.], [0., .2]])
        p0 = np.array([110., 125.])
        outputs = []
        for k in (.8, 1., 2.):
            m = self.m * k
            h = geo.projection(m)
            motion, length = geo.convert(a, m)
            x = geo.project(np.linalg.inv(h), p0)
            q = x + np.vstack([np.zeros(2), motion.cumsum(0)])
            size = geo.footprint(m, np.stack([np.eye(3)] * 2), q, length)
            outputs.append(np.column_stack([geo.project(h, q), size]))
        np.testing.assert_allclose(outputs[0], outputs[1], atol=1.e-5)
        np.testing.assert_allclose(outputs[2], outputs[1], atol=1.e-5)

    def test_virtual_targets_preserve_different_constraints(self):
        h = np.stack([self.h @ np.diag([100., 100., 1.])] * 3)
        w = np.array([[.04, -.1], [.08, 0], [.15, .06]])
        r = geo.labels(h, w, paired=True)
        np.testing.assert_allclose(r['virtual'][0], r['truth'][0])
        np.testing.assert_allclose(r['paired'][-1], r['truth'][-1])
        self.assertGreater(geo.norm(r['virtual'][-1] - r['truth'][-1]), 1.)
        self.assertGreater(geo.norm(r['paired'][0] - r['truth'][0]), 1.)

    def test_orientation_and_depth(self):
        with self.assertRaises(ValueError):
            geo.center_scale(-self.m * [1, 1, 1, -1, -1, -1])
        with self.assertRaises(ValueError):
            geo.local_scale(self.h, np.array([0., -500.]))


@unittest.skipUnless((paths.OUT / 'locked.json').exists(), 'Requires the H production lock')
class FrozenReplayTest(unittest.TestCase):
    @torch.inference_mode()
    def test_no_future_or_target_dependency(self):
        torch.set_num_threads(1)
        row = data_h.sample(paths.OUT, 'val', 0, supervision=False)
        batch = data_h.stack([row], 'cpu')
        self.assertEqual(set(batch), set(data_h.INPUTS))
        for arm in replay_i.ARMS:
            net = runtime_h.restore(paths.OUT, arm, 'cpu')
            self.assertFalse(net.training or any(p.requires_grad for p in net.parameters()))
            m = net.space.geometry(batch['visual'][:, 0])[0].numpy()
            full, size = replay_i.virtual_replay(net, arm, batch, m)
            short, diameter = replay_i.virtual_replay(net, arm, data_h.sequence(batch, 24), m)
            np.testing.assert_allclose(full[:, :25], short, rtol=0., atol=.001)
            np.testing.assert_allclose(size[0][:25], diameter[0], rtol=0., atol=.0001)


@unittest.skipUnless((score_i.OUT / 'results.json').exists(), 'Requires 007-I reports')
class ReportTest(unittest.TestCase):
    def test_reproduced_primary_means_and_counts(self):
        data = json.loads((score_i.OUT / 'results.json').read_text())['runs']
        old = json.loads((paths.OUT / 'results.json').read_text())
        for split, count in [('test', 24576), ('unseen', 3072), ('long', 50400)]:
            for arm in ('H3', 'H4'):
                result = data['70801'][split][arm]
                for stage in score_i.STAGES:
                    self.assertEqual(result[stage]['steps'], count)
                for field in ('mean', 'exit', 'p95'):
                    self.assertAlmostEqual(result['I0'][field], old[split][arm][field], places=4)
                for run in data.values():
                    self.assertLess(max(run['checks']['splits'][split].values()), .005)

    def test_sleeping_and_matched_starts(self):
        for arm in ('H3', 'H4'):
            with np.load(paths.path(score_i.OUT / 'pred/long', 32)) as z:
                self.assertEqual(z['kind'], 'sleep')
                np.testing.assert_allclose(z[arm+'_I0'], z[arm+'_I4'], atol=.0001, rtol=0)
            for i in (29, 30, 31):
                with np.load(paths.path(score_i.OUT / 'pred/test', i)) as z:
                    for k in ('paired', 'fixed', 'reset'):
                        np.testing.assert_allclose(z[arm+'_'+k][0], z['paired'][0], atol=.0001)
                    np.testing.assert_allclose(z['paired'][-1], z['truth'][-1], atol=.0001)


if __name__ == '__main__':
    unittest.main()
