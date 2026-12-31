"""Synthetic CPU controls for frozen interventions and independent-frame training."""

import unittest

import torch

from memory_d import FROZEN, IndependentFrames, intervene, prior, stream
from network import Tracker


def replay(model, rgb, clicks, mode):
    return tuple(torch.cat(parts, dim=1) for parts in zip(*stream(model, rgb, clicks, mode)))


class MemoryControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            cls.tracker = Tracker().eval()
            cls.independent = IndependentFrames().eval()
            cls.independent.load_state_dict(cls.tracker.state_dict(), strict=True)
            # Different B, T and query counts expose accidental flattening permutations.
            cls.rgb = torch.randn(2, 4, 3, 224, 224)
            cls.clicks = torch.tensor([
                [[43., 91.], [147., 105.], [90., 160.]],
                [[202., 73.], [116., 110.], [62., 123.]],
            ])
            with torch.no_grad():
                cls.outputs = {mode: replay(cls.tracker, cls.rgb, cls.clicks, mode)
                               for mode in FROZEN}

    def test_boundary_sources(self):
        previous, first, initial = (torch.full((6, 9, 192), k) for k in (3, 2, 1))
        for mode, agent, slots in (("full", 3, 3), ("agent_only", 3, 2),
                                   ("slots_only", 2, 3), ("first", 2, 2), ("reset", 1, 1)):
            with self.subTest(mode=mode):
                state = intervene(mode, previous, first, initial)
                self.assertTrue((state[:, 0] == agent).all())
                self.assertTrue((state[:, 1:] == slots).all())

    @torch.no_grad()
    def test_vectorized_and_streaming_equivalence(self):
        for model, mode in ((self.tracker, "full"), (self.independent, "reset")):
            output, carry = model(self.rgb, self.clicks)
            for expected, actual in zip(self.outputs[mode], output, strict=True):
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
            if mode == "reset":
                self.assertIsNone(carry)
        with self.assertRaises(ValueError):
            self.independent(self.rgb, self.clicks, carry=(None, None))

    def test_shared_prefix(self):
        for mode in ("agent_only", "slots_only", "first", "reset"):
            length = 1 if mode == "reset" else 2
            for full, control in zip(self.outputs["full"], self.outputs[mode], strict=True):
                torch.testing.assert_close(full[:, :length], control[:, :length])
            # Verify that the intervention actually changed the next frame.
            self.assertFalse(torch.allclose(self.outputs["full"][0][:, length],
                                            self.outputs[mode][0][:, length]))

    @torch.no_grad()
    def test_middle_frames_do_not_affect_reference_controls(self):
        altered = self.rgb.clone()
        altered[:, 1:-1] *= -1
        for mode in ("first", "reset", "full"):
            modified = replay(self.tracker, altered, self.clicks, mode)
            for before, after in zip(self.outputs[mode], modified, strict=True):
                if mode == "full":
                    self.assertFalse(torch.allclose(before[:, -1], after[:, -1]))
                else:
                    torch.testing.assert_close(before[:, -1], after[:, -1])

    @torch.no_grad()
    def test_frame_zero_reference_and_learned_slots(self):
        _, (first, reference) = self.tracker(self.rgb[:, :1], self.clicks)
        initial = prior(reference, self.tracker.slots)
        torch.testing.assert_close(initial[:, 0], reference.flatten(0, 1))
        torch.testing.assert_close(initial[:, 1:], self.tracker.slots.expand(6, -1, -1))
        for mode, state in (("first", first), ("reset", initial)):
            # Deliberately invalid later clicks cannot replace the original reference.
            last, (_, ref) = self.tracker(self.rgb[:, -1:], torch.full_like(self.clicks, torch.nan),
                                          (state, reference))
            torch.testing.assert_close(ref, reference)
            for predicted, result in zip(self.outputs[mode], last, strict=True):
                torch.testing.assert_close(predicted[:, -1:], result)

    def test_last_frame_gradient_paths(self):
        model = self.independent
        x = self.rgb.clone().requires_grad_()
        output, _ = model(x, self.clicks, truncate=2)
        sum(part[:, -1].square().mean() for part in output).backward()
        for param in (model.slots, model.encoder.stem[0][0].weight, model.encoder.blocks[0].linear1.weight,
                      model.initializer[0].weight, model.memory[1].gate.weight):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[:, 0].abs().sum().item(), 0)
        self.assertGreater(x.grad[:, -1].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, 1:-1].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
