"""007-Q route parity, feature alignment, safe aggregation and memory retirement."""
from importlib import import_module
from types import SimpleNamespace
import unittest

import numpy as np

q = import_module('experiments.007_spatial_memory.routes_q')


class FakePlayer:
    """Return the commands unchanged, asserting that memory identity is stable."""

    def __init__(self):
        self.batches = []

    def batch(self, packed, h, position, previous, blocked, quality, plans, old=None):
        ids = packed[:, 0, 0, 0]
        if old is not None:
            np.testing.assert_array_equal(old[:, 0], ids)
        self.batches.append(tuple(ids))
        output = np.pad(plans, ((0, 0), (0, 0), (0, 0), (0, 2)))
        return output, ids[:, None]

    def forecast(self, packed, h, position, previous, blocked, quality, plans):
        return np.pad(plans, ((0, 0), (0, 0), (0, 2)))

    def reset(self):
        pass


class QRoutes(unittest.TestCase):
    def test_matching_chart_and_frame(self):
        charts = np.eye(3)[None].repeat(4, 0)
        charts[1, 0, 2] = 1.
        rgb = [np.full((1, 1, 3), i, np.uint8) for i in (1, 1, 2, 1)]
        mapping = q.correspondence(charts, [1, 1, 2, 1])
        np.testing.assert_array_equal(mapping, [0, 1, 2, 0])
        seen = []
        def infer(frame):
            seen.append(frame)
            return float(frame[0, 0, 0])
        def pack(frame, z, h):
            return np.full(q.SHAPE, z + 10*h[0, 2], np.float16)
        frames = [(image, h, None, None) for image, h in zip(rgb, charts)]
        values, n = q.fused(frames, mapping, SimpleNamespace(infer=infer), pack)
        self.assertEqual(n, 2)
        self.assertEqual(len(seen), 2)
        np.testing.assert_array_equal(values[:, 0, 0, 0], [1, 11, 2])

    def test_corrupt_geometry_is_rejected(self):
        frame = (np.zeros((1, 1, 3), np.uint8), np.eye(3), None, None)
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            q.fused([frame], np.array([0]), SimpleNamespace(infer=lambda x: 0),
                    lambda *args: np.full(q.SHAPE, np.nan, np.float16))

    def test_controller_parity_and_memory_retirement(self):
        h = np.array([[24., 0., 320.], [0., -24., 180.], [0., 0., 1.]])
        frames = []
        for i in [1, 2]:
            mask = np.ones((96, 96), bool) if i == 2 else np.zeros((96, 96), bool)
            features = np.full((1, 1, 1), i)
            frames.append([(features, h, 'good', mask)]*len(q.benchmark.TICKS))
        player = FakePlayer()
        scenes = [SimpleNamespace(goal=np.array([x, 0.])) for x in [1., 2.]]
        runs = q.paired_runs(player, scenes, frames)
        self.assertIn((1, 2, 2), player.batches)
        self.assertIn((1,), player.batches)
        for idx, scene in enumerate(scenes):
            for guard in [0, 1]:
                expected = q.benchmark.walk(frames[idx], scene.goal, guarded=bool(guard))
                path, extras = runs[2*idx+guard]
                np.testing.assert_allclose(path, expected[0], atol=1.e-12)
                self.assertEqual(extras, expected[1])

    def test_invalid_path_cannot_be_scored(self):
        scene = q.Scene(0)
        bad = np.zeros((len(q.benchmark.TICKS) + 1, 3))
        bad[25, 0] = 1.
        with self.assertRaisesRegex(ValueError, 'Invalid route'):
            q.annotate(scene, (bad, {}))

    def test_paired_scoring_uses_the_feasible_denominator(self):
        silent = dict(moved=False, hit=False, edge=False, reached=False, success=False, stalled=True)
        reached = dict(moved=True, hit=False, edge=False, reached=True, success=True, stalled=False)
        rows = [dict(case=case, arms=dict(C=reached, blind=silent, P_B=silent, E=reached), probes={})
                for case in ('plane', 'edge')]
        data = q.summarize(rows)['overall']['C']
        self.assertEqual(data['feasible'], 1)
        self.assertEqual(data['safe_arrivals'], 1)
        self.assertEqual(data['paired']['P_B']['success']['only_model'], 1)
        self.assertEqual(data['paired']['E']['success']['both'], 1)


if __name__ == '__main__':
    unittest.main()
