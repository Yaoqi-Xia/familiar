"""Check the parallelized memory horizon probe against direct suffix replay on CPU."""

import unittest

import torch

from network import Tracker
from objective import Objective
from window_d import windows, predict_windows, repeated_current


class WindowTests(unittest.TestCase):
    @torch.inference_mode()
    def test_copies_ignore_intervening_images_and_match_update_count(self):
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(89)
            model = Tracker().eval()
            rgb = torch.randn(2, 6, 3, 224, 224)
            clicks = torch.rand(2, 3, 2) * 110 + 53
            _, initial = model(rgb[:, :1], clicks)
            lengths = (0, 1, 2, 8)
            outputs = list(repeated_current(model, rgb, clicks, lengths))
            for t in (1, 3, 5):
                for i, k in enumerate(lengths):
                    copies = rgb[:, t:t+1].repeat(1, min(k+1, t), 1, 1, 1)
                    expected, _ = model(copies, clicks, initial)
                    for actual, target in zip(outputs[t], expected):
                        torch.testing.assert_close(actual[i], target[:, -1:], rtol=2e-4, atol=2e-5)

    @torch.inference_mode()
    def test_individual_suffixes(self):
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            model = Tracker().eval()
            rgb = torch.randn(2, 7, 3, 224, 224)
            clicks = torch.rand(2, 3, 2) * 110 + 53
            first_output, initial = model(rgb[:, :1], clicks)
            lengths = (0, 1, 3)
            frame_outputs = list(windows(model, rgb, clicks, lengths))
            for t in (0, 1, 2, 4, 6):
                for i, k in enumerate((*lengths, 6)):
                    if t == 0:
                        expected = first_output
                    else:
                        start = max(t-k, 1)
                        expected, _ = model(rgb[:, start:t+1], clicks, initial)
                    for actual, target in zip(frame_outputs[t], expected, strict=True):
                        torch.testing.assert_close(actual[i], target[:, -1:], rtol=2e-4, atol=2e-5)

    @torch.inference_mode()
    def test_decoded_axes(self):
        torch.set_num_threads(2)

        class Fake:
            kinds = ["mixed"] * 8

            def batch(self, ids):
                return rgb, clicks[:, None], None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = Tracker().eval()
            rgb = torch.randn(8, 6, 3, 224, 224)
            clicks = torch.rand(8, 4, 2) * 90 + 60
            obj = Objective(torch.ones(3))
            result = predict_windows(model, obj, Fake())
            for name, start in [("first", 5), ("last2", 3), ("full", 1)]:
                _, initial = model(rgb[:, :1], clicks)
                xy, states = obj.decode(model(rgb[:, start:], clicks, initial)[0])
                xy[..., 1] -= 49
                torch.testing.assert_close(torch.from_numpy(result[name][0][:, -1]),
                                           (xy[:, -1] + .5) / .35 - .5, atol=.002, rtol=1e-4)
                torch.testing.assert_close(torch.from_numpy(result[name][1][:, -1]), states[:, -1])


if __name__ == "__main__":
    unittest.main()
