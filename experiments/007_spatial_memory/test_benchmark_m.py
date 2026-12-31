"""CPU checks for the online 007-M benchmark."""
from contextlib import nullcontext
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

if __package__:
    from . import base_m, benchmark_m as b
else:
    import base_m, benchmark_m as b


class BenchmarkTests(unittest.TestCase):
    def test_online_recreates_batched_geometry_and_support(self):
        rng = np.random.default_rng(3142)
        image = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        rgb = np.stack([np.roll(image, (j, 2*j), (0, 1)) for j in range(7)])
        commands = rng.uniform(-.5, .5, (6, 2))
        m = np.array([4.1, -.15, .0004, .25, -2.75, .005], dtype='f')
        click = np.array([141., 182.], dtype='f')
        offline = b.tracks_h.extract(rgb)
        xy, first, _ = base_m.paths_for(torch.from_numpy(m[None]), torch.from_numpy(click[None]),
                                        commands[None], torch.from_numpy(offline['short'][None]))

        def gray(frame):
            return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        desk = b.Desk(gray(rgb[0]), m, click)
        for j, frame in enumerate(rgb[1:]):
            initial, now, chart, support = desk.step(gray(frame), commands[j])
            np.testing.assert_allclose(chart, offline['short'][j], rtol=1.e-6, atol=1.e-6)
            self.assertEqual(support, round(32*offline['info'][j, 0]))
            np.testing.assert_allclose(initial, first[0, j+1], atol=.0002, rtol=0)
            np.testing.assert_allclose(now, xy[0, j+1], atol=.0002, rtol=0)

    def test_replay_respects_order_and_copies_shared_output(self):
        class Moving:
            def reset(self, rgb, click):
                self.xy = click.copy()

            def step(self, rgb, command_l):
                self.xy += command_l*rgb
                return self.xy

        rgb = np.array([4, 2, 1, 0])
        commands = np.ones((3, 2))
        times, path = b.replay(Moving(), rgb, np.zeros(2), commands)
        np.testing.assert_array_equal(path, [[0, 0], [2, 2], [3, 3], [3, 3]])
        self.assertEqual(len(times), 4)
        with self.assertRaises(ValueError):
            b.replay(Moving(), rgb, np.zeros(2), commands[:-1])

    def test_fps_counts_all_frames_including_latency_spikes(self):
        result = b.latency([[2., 4.], [4., 90.]])
        self.assertEqual(result['frames'], 4)
        self.assertEqual(result['fps'], 40.)
        self.assertEqual(result['median_ms'], 4.)
        self.assertEqual(result['over_15hz'], 1)

    def test_rejections_ignore_reference_but_accepted_ref_changes_count(self):
        path = np.zeros((4, 2))
        saved = dict(D=path, D_accept=[True, False, True], D_ref=[0, 1, 0])
        counters = [(2, 1, 0), (3, 1, 0), (6, 2, 1)]
        with patch.object(np, 'load', return_value=nullcontext(saved)):
            diff, changed = b.difference('D', 0, path, counters)
        np.testing.assert_array_equal(diff, np.zeros(3))
        self.assertEqual(changed, 1)

    def test_first_view_arm_reads_its_own_decisions_and_preserves_defaults(self):
        self.assertEqual(b.ARMS, ('P1', 'M0', 'D'))
        path = np.zeros((3, 2))
        saved = dict(C=path, C_accept=[False, True], C_ref=[0, 0])
        with patch.object(np, 'load', return_value=nullcontext(saved)) as opened:
            diff, changed = b.difference('C', 0, path, [(1, 0, 0), (3, 1, 0)])
        opened.assert_called_once_with(b.OUT/'pred'/'val'/'group_0000.npz')
        np.testing.assert_array_equal(diff, np.zeros(2))
        self.assertEqual(changed, 0)


if __name__ == '__main__':
    unittest.main()
