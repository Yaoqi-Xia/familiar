"""Tests for P5 independent scoring and paired action selection."""
from importlib import import_module
import unittest

import numpy as np

p = import_module('experiments.007_spatial_memory.routes_p')
Prop = import_module('experiments.007_spatial_memory.scene_o').Prop


class Echo:
    def reset(self):
        self.observed = []

    def forecast(self, rgb, h, state, previous, blocked, quality, commands):
        self.observed.append((state.copy(), previous.copy(), blocked, quality))
        if commands.shape not in ((9, 4, 3), (3, 4, 3)):
            raise AssertionError('Candidate branches must share a single observation')
        return np.pad(commands, [(0, 0), (0, 0), (0, 2)])


class RouteTest(unittest.TestCase):
    def setUp(self):
        self.scene = p.Scene(0)
        h = np.array([[24., 0., 310.], [0., -24., 180.], [0., 0., 1.]])
        self.frames = [(None, h, 'good', np.ones((96, 96), bool))] * len(p.TICKS)

    def test_turning_basis_and_limits(self):
        for angle in (0., -np.pi/2, np.pi/3, np.pi*4):
            state = np.array([0., 0., angle])
            commands = p.candidates(state, self.scene.goal)
            d = p.desk_steps(angle, commands)
            np.testing.assert_allclose(d[0].sum(0), [1., 0.], atol=1.e-8)
            self.assertLessEqual(abs(commands[:, :, 2]).max(), p.TURN)
            self.assertLessEqual(np.linalg.norm(d, axis=2).max(), .2500001)
        np.testing.assert_allclose(p.desk_steps(np.pi/2, np.array([[[0., 1., 0.], [0., -1., 0.]]])),
                                   [[[-1., 0.], [1., 0.]]], atol=1.e-7)

    def test_recurrent_calls_and_terminal_hold(self):
        echo = Echo()
        path, stats = p.walk(self.frames, self.scene.goal, echo, True)
        np.testing.assert_allclose(path[29:, :2], np.tile(self.scene.goal, (22, 1)), atol=1.e-8)
        self.assertEqual(len(echo.observed), 29)
        np.testing.assert_allclose(echo.observed[6][1], [.25, 0., -p.TURN], atol=1.e-7)
        self.assertTrue(p.score(self.scene, path)['success'])
        self.assertEqual(stats['waiting'], 0)
        self.assertTrue(p.score(p.Scene(32), path)['hit'])
        self.assertTrue(p.score(p.Scene(128), path)['edge'])
        self.assertFalse(any(o[2] for o in echo.observed))

    def test_guard_and_no_hidden_clipping(self):
        echo = Echo()
        self.frames[0][3].fill(False)
        held, stats = p.walk(self.frames, self.scene.goal, echo, True)
        np.testing.assert_array_equal(held, 0.)
        self.assertEqual(stats['veto_ticks'], 45)
        self.assertTrue(all(o[2] for o in echo.observed[6:]))
        path, _ = p.walk(self.frames, self.scene.goal, echo, False)
        self.assertTrue(p.score(p.Scene(32), path)['reached'])
        self.assertFalse(p.score(p.Scene(32), path)['success'])

    def test_risk_changes_first_action(self):
        state = np.zeros(3)
        seq = p.candidates(state, self.scene.goal)
        d = p.desk_steps(0., seq)
        pred = np.pad(seq, [(0, 0), (0, 0), (0, 2)])
        pred[0, -1, 3] = 1.
        self.assertEqual(p.rank(state, self.scene.goal, d, None, np.zeros(2))[0][0], 0)
        self.assertNotEqual(p.rank(state, self.scene.goal, d, pred, np.zeros(2))[0][0], 0)

    def test_rotation_and_reversal_probes(self):
        probes = p.maneuvers(self.frames[5], Echo())
        for metric, actual in probes.items():
            self.assertAlmostEqual(actual, 1. if metric.endswith('correct') else 0.)
        analytic = p.analytic_checks()
        self.assertAlmostEqual(analytic['turn_deg'], 360.)
        self.assertAlmostEqual(analytic['turn_drift_L'], 0.)
        self.assertAlmostEqual(analytic['forward_peak_L'], 3.)
        self.assertAlmostEqual(analytic['reversal_residual_L'], 0.)

    def test_dynamic_object_can_appear_during_idle(self):
        scene = p.Scene(160)
        prop = scene.props[0]
        held = np.tile([prop.x, prop.y, 0.], (len(p.TICKS) + 1, 1))
        observed = p.score(scene, held)
        self.assertEqual(observed['collision_ticks'], 20)
        self.assertTrue(observed['stalled'])

    def test_sweep_crossing_between_safe_ends(self):
        a = np.array([[-.125, 1.499], [-.125, 1.5], [0., 0.], [0., 2.]])
        b = a.copy()
        b[:2, 0] += .25
        cup = Prop(0., 0., 1., 1., 1., True)
        np.testing.assert_array_equal(p.swept(a, b, cup), [True, False, True, False])
        book = Prop(0., 0., 1., 1., .3)
        a = np.array([[1.4, 1.4], [1.3, 1.3], [0., 0.], [-2., 1.4], [-2., 1.5]])
        b = a.copy()
        b[3:, 0] = 2.
        np.testing.assert_array_equal(p.swept(a, b, book), [False, True, True, True, False])


if __name__ == '__main__':
    unittest.main()
