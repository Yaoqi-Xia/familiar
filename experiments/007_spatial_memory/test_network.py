"""Regression tests for chronological inference and supervision boundaries."""

import unittest

import torch

from network import Tracker
from objective import Objective


class TrackerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(9)
        cls.model = Tracker().eval()
        cls.x = torch.randn(1, 5, 3, 224, 224)
        cls.clicks = torch.tensor([[[44., 79.], [174., 124.], [140., 93.], [71., 150.]]])

    @torch.no_grad()
    def test_chunk_replay_and_no_future_leakage(self):
        full, _ = self.model(self.x, self.clicks)
        start, state = self.model(self.x[:, :2], self.clicks)
        # Once initialized, later updates use carried state, even with invalid clicks.
        end, _ = self.model(self.x[:, 2:], self.clicks * float("nan"), state)
        for whole, a, b in zip(full, start, end):
            torch.testing.assert_close(whole, torch.cat([a, b], 1), rtol=2e-4, atol=2e-5)

    @torch.no_grad()
    def test_independent_anchor_queries(self):
        all_queries, _ = self.model(self.x, self.clicks)
        one, _ = self.model(self.x, self.clicks[:, 2:3])
        for combined, separate in zip(all_queries, one):
            torch.testing.assert_close(combined[:, :, 2:3], separate, rtol=2e-4, atol=2e-5)

    def test_labels_and_gradients(self):
        loss = Objective(torch.ones(3))
        result, _ = self.model(self.x[:, :2], self.clicks)
        truth = self.clicks[:, None].repeat(1, 2, 1, 1)
        status = torch.tensor([[[0, 0, 0, 0], [0, 1, 2, 0]]])
        normal = loss(result, truth, status)
        truth[:, 1, 1:3] = float("nan")
        self.assertTrue(torch.equal(normal, loss(result, truth, status)))
        normal.backward()
        for p in (self.model.slots, self.model.encoder.stem[0][0].weight,
                  self.model.encoder.blocks[0].linear1.weight, self.model.initializer[0].weight,
                  self.model.memory[1].gate.weight, self.model.render.queries[1].weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)

    def test_subcell_coordinate_decode(self):
        loss = Objective(torch.ones(3))
        logits = torch.full((1, 1, 1, 3136), -80.)
        logits[..., 56 * 19 + 26] = 0
        offset = torch.tensor([.25, -.125]).view(1, 1, 1, 2, 1)
        xy, vis = loss.decode((logits, offset, torch.tensor([[[[4., 0., 0.]]]])))
        torch.testing.assert_close(xy.flatten(), torch.tensor([106.5, 77.]))
        self.assertEqual(vis.item(), 0)


if __name__ == "__main__":
    unittest.main()
