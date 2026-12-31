"""Regression tests for 007-E crops, inference and scoring."""

import unittest

import numpy as np
import torch

from inputs_e import SEED, STEPS, BATCH, LENGTH, patch, plan
from refiner_e import Refiner, losses, correction
from score_e import metrics, qualify


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_plan_matches_four_frame_windows(self):
        entries, noise = plan(1024)
        self.assertEqual(len(entries), STEPS*BATCH)
        clip, anchor, start, mode = entries.T
        np.testing.assert_array_equal(np.bincount(mode), [38400,9600,9600,3200,3200])
        self.assertTrue((start >= 1).all() and (start+LENGTH <= 48).all())
        self.assertEqual((clip.max(), anchor.max()), (1023,3))
        self.assertTrue((abs(noise[mode==4]).max(2)>48).all())
        self.assertTrue((abs(noise[mode!=4]).max(2)<=48).all())
        np.testing.assert_array_equal(plan(1024)[1], noise)

    def test_subpixel_center_and_boundary(self):
        image = np.repeat(np.arange(220, dtype=np.float32)[None], 220, axis=0)
        for size in (160,64):
            p = patch(image, (100.25, 20), size)
            self.assertAlmostEqual(p.mean(), 100.25, places=4)
            left = patch(image, (0., 100.), size)
            self.assertTrue((left[:, :size//2] == 0).all())

    def test_grid_includes_extremes_and_correct_sign(self):
        m = Refiner()
        for x, y in [(-48, 48), (0,0), (30, -12)]:
            i = torch.where((m.grid == torch.tensor([x,y])).all(1))[0].item()
            coords = m.at[:, i]
            np.testing.assert_array_equal(coords//80-m.ref_index//32, (y+48)//2)
            np.testing.assert_array_equal(coords%80-m.ref_index%32, (x+48)//2)

    def test_decoder_handles_single_pixel_peak_and_mixture(self):
        m = Refiner()
        scores = torch.full((1,49**2), -100.)
        scores[0, 21*49+29] = 8.
        result = m.decode(scores, torch.zeros_like(scores), torch.zeros_like(scores))
        torch.testing.assert_close(result[1], torch.tensor([[10., -6.]]))
        half = correction((scores,result[1],torch.zeros(1)))
        torch.testing.assert_close(half, torch.tensor([[5., -3.]]))

    def test_no_cross_frame_leakage(self):
        torch.manual_seed(SEED)
        m = Refiner().eval()
        with torch.no_grad():
            r = torch.randint(256, (3,64,64), dtype=torch.uint8)
            s = torch.randint(256, (3,160,160), dtype=torch.uint8)
            a = correction(m(r, s))
            s[-1].zero_()
            b = correction(m(r, s))
            torch.testing.assert_close(a[:2], b[:2])

    def test_outside_trains_only_rejection(self):
        m = Refiner()
        logits = torch.zeros((4,49**2), requires_grad=True)
        raw = torch.full((4,2), 12., requires_grad=True)
        conf = torch.zeros(4, requires_grad=True)
        loss, parts = losses((logits,raw,conf), torch.full_like(raw, 55.), m.grid, .5)
        loss.backward()
        self.assertTrue((parts[1:4] == 0).all())
        self.assertTrue((conf.grad > 0).all())
        self.assertTrue((logits.grad == 0).all() and (raw.grad == 0).all())

    def test_motion_loss_measures_velocity_error_and_resets(self):
        m = Refiner()
        pred = torch.zeros(8,2)
        values = torch.zeros(8,49**2), pred, torch.zeros(8)
        target = pred.clone()
        target[4:] = 4
        self.assertEqual(losses(values, target, m.grid,.5)[1][3], 0.)
        target[-1] = 8
        a, parts = losses(values, target, m.grid, .5)
        b, _ = losses(values, target, m.grid, 0.)
        self.assertGreater(float(parts[3]), 0)
        torch.testing.assert_close(a-b, .5*parts[3])


class ScoreTests(unittest.TestCase):
    def test_hidden_and_rejected_points(self):
        truth = np.zeros((1,4,2,2), np.float32)
        pred = truth.copy()
        pred[0,0] = 300
        pred[0,2,0] = [3,4]
        pred[0,1:,1] = np.nan
        vis = np.zeros((1,4,2), np.uint8)
        vis[0,2,0] = 1
        vis[0,1:,1] = 1
        x = metrics(truth, pred, vis, np.array([[True,False]]), np.ones((1,3)), truth)
        self.assertEqual(x["points"], 6)
        self.assertEqual(x["coverage"], 2/6)
        self.assertEqual(x["hit5"], 2/6)
        self.assertAlmostEqual(x["mean"], 5/3)
        self.assertEqual(x["step"], 5)
        self.assertIn("coverage", qualify(x))
        none = metrics(truth, np.full_like(pred, np.nan), np.ones_like(vis),
                       np.zeros((1,2), bool), np.ones((1,3)), truth)
        self.assertEqual(none["coverage"], 0.)
        self.assertIsNone(none["mean"])
        self.assertTrue(qualify(none))

    def test_pass_boundaries(self):
        nominal = dict(mean=4.99,p50=2.99,p95=14.99,step=1.99,coverage=.9901,fps=30)
        self.assertFalse(qualify(nominal))
        self.assertEqual(len(qualify(nominal, True)), 6)
        self.assertEqual(qualify(dict(nominal, p95=15, coverage=.99)), ["p95","coverage"])


if __name__ == "__main__":
    unittest.main()
