"""007-C training order, validation rule and inference boundaries."""

from collections import Counter
import unittest

import numpy as np
import torch

from curriculum import order
from formal import validation_score
from scene import full_schedule
from trainer_c import infer, learning_rate


class CurriculumTests(unittest.TestCase):
    def test_eligibility_and_repeats(self):
        kinds = [e[3] for e in full_schedule() if e[0] == "train"]
        for epoch in range(1, 13):
            count = (128, 256, 512, 512)[(epoch - 1) // 3]
            seen = kinds[:count]
            ids = order(epoch, seen, 71)
            np.testing.assert_array_equal(ids, order(epoch, seen, 71))
            self.assertEqual(len(ids), 512)
            eligible = {i for i, k in enumerate(seen) if epoch >= 10 or k != "out_of_view"}
            self.assertEqual(set(ids), eligible)
            self.assertEqual(set(ids[:len(eligible)]), eligible)
            repeats = Counter(ids)
            self.assertLessEqual(max(repeats.values()) - min(repeats.values()), 1)
            self.assertEqual("occlusion" in {kinds[i] for i in ids}, epoch >= 7)
            self.assertEqual("out_of_view" in {kinds[i] for i in ids}, epoch >= 10)

    def test_validation_and_lr(self):
        scores = [{"mean_px224": 5, "visibility_accuracy": .95},
                  {"mean_px224": 4, "visibility_accuracy": .90}]
        self.assertIs(min(scores, key=validation_score), scores[0])
        schedule = [learning_rate(i) for i in range(1, 769)]
        self.assertEqual(schedule[37], .0003)
        self.assertEqual(schedule[-1], 0.)
        self.assertTrue(all(np.diff(schedule[:38]) > 0))
        self.assertTrue(all(np.diff(schedule[37:]) < 0))

    def test_init_only_and_stream_resets(self):
        class Set:
            kinds = ["translation"] * 16

            def batch(self, ids):
                images = torch.arange(48).expand(len(ids), 48)
                points = torch.full((len(ids), 48, 4, 2), torch.nan)
                points[:, 0, :, 0] = torch.from_numpy(ids[:, None]).float()
                points[:, 0, :, 1] = 49.
                return images, points, None

        class MockTracker:
            def eval(self):
                return self

            def __call__(self, frames, clicks, carry=None):
                start = 0 if carry is None else carry
                self_test.assertEqual(int(frames[0, 0]), start)
                self_test.assertTrue(torch.isfinite(clicks).all())
                xy = clicks[:, None] + frames[..., None, None]
                return (xy, xy[..., 0].long() % 3), start + frames.shape[1]

            def decode(self, output):
                return output

        self_test = self
        model = MockTracker()
        xy, vis = infer(model, model, Set())
        stream_xy, stream_vis = infer(model, model, Set(), streaming=True)
        np.testing.assert_array_equal(xy, stream_xy)
        np.testing.assert_array_equal(vis, stream_vis)
        self.assertAlmostEqual(float(xy[-1, -1, 0, 0]), (15 + 47 + .5) / .35 - .5, places=4)
        self.assertAlmostEqual(float(xy[-1, -1, 0, 1]), (47 + .5) / .35 - .5, places=4)


if __name__ == "__main__":
    unittest.main()
