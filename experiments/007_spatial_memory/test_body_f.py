"""Small synthetic consistency checks. No trained weights or held-out archives."""

import unittest

import numpy as np
import torch

if __package__:
    from .body_f import ARMS, DATA, OUT, Body, Player, Tracker
    from .play_f import Desk, frame
else:
    from body_f import ARMS, DATA, OUT, Body, Player, Tracker
    from play_f import Desk, frame


class TestBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(100)
        torch.set_num_threads(1)
        cls.net = Tracker().eval()
        cls.tokens = torch.randn(2, 196, 192)
        cls.ref = torch.randn(2, 1, 192)
        cls.act = torch.rand(2, 11, 2) - .5
        cls.act[:, -3:] = 0
        cls.start = torch.tensor([[170., 135.], [234., 160.]])

    def create(self, arm):
        module = Body(self.net, arm).eval()
        return module, module.begin(self.tokens, self.ref, self.start)

    @torch.inference_mode()
    def test_batch_matches_player_and_holds(self):
        for arm in ("F1", "F2", "F3", "F4"):
            module, ctx = self.create(arm)
            expected, aux, _ = module.rollout(ctx, self.start, self.act)
            carried = None
            steps, velocities = [], []
            for act in self.act.split(1, 1):
                obs, vel, carried = module.rollout(ctx, self.start, act, carried)
                steps.append(obs)
                velocities.append(vel)
            torch.testing.assert_close(expected, torch.cat(steps, 1), atol=1e-4, rtol=0.)
            if aux is not None:
                torch.testing.assert_close(aux, torch.cat(velocities, 1), atol=1e-5, rtol=0.)
            torch.testing.assert_close(expected[:, -4], expected[:, -1], atol=1e-4, rtol=0.)

    @torch.inference_mode()
    def test_no_history_matches_fresh_click(self):
        for arm in ("F2", "F3", "F4"):
            module, ctx = self.create(arm)
            expected = torch.cat([module.rollout(ctx, self.start, a)[0] for a in self.act.split(1, 1)], 1)
            reset = module.rollout(ctx, self.start, self.act, intervention="no_history")[0]
            torch.testing.assert_close(expected, reset, atol=1e-4, rtol=0.)

    @torch.inference_mode()
    def test_closed_loop_has_no_teacher_dependency(self):
        for arm in ("F3", "F4"):
            module, ctx = self.create(arm)
            off = torch.zeros_like(self.act[:, :, :1], dtype=torch.bool)
            fake = torch.randn_like(self.act)
            a = module.rollout(ctx, self.start, self.act)[0]
            b = module.rollout(ctx, self.start, self.act, teacher=(fake, fake, off))[0]
            torch.testing.assert_close(a, b)
            c = module.rollout(ctx, self.start, self.act, teacher=(fake, fake, ~off))[0]
            self.assertGreater((b - c).abs().max().item(), 1.e-5)

    def test_motion_and_mask_gradients(self):
        module, ctx = self.create("F4")
        pred, movement, _ = module.rollout(ctx, self.start, self.act)
        (pred.mean() + movement.mean()).backward()
        for sub in (module.memory, module.mask, module.body, module.action, module.motion):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in sub.parameters()), 0)
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))

    @unittest.skipUnless((OUT / "locked.json").is_file() and (DATA / "val" / "clip_0000.npz").is_file(),
                         "Requires locked 007-F checkpoints and validation scenes")
    def test_trained_players_are_independent_of_overlays(self):
        for arm in ARMS:
            desk = Desk(DATA / "val" / "clip_0000.npz", Player(OUT, arm))
            baseline = desk.rgb.copy()
            trials = []
            for visible in (False, True):
                desk.reset()
                points = []
                for key in ("D", "W", "A", "S", "DS", "A", ""):
                    for _ in range(4):
                        desk.step(key)
                        frame(desk, arm, "REPLAY", truth=visible, prediction=visible)
                        points.append(desk.pred.copy())
                trials.append(np.stack(points))
            np.testing.assert_array_equal(desk.rgb, baseline)
            np.testing.assert_allclose(trials[0], trials[1], rtol=0, atol=.001)


if __name__ == "__main__":
    unittest.main()
