"""CPU-only C2 controls. All clip metadata is synthetic, with no dataset reads."""

from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from curriculum import Clips, order
from schedule_c2 import balanced_plan, mixed_plan
import train_c2
from trainer_c import learning_rate


KINDS = ("translation", "pitch", "approach", "mixed", "occlusion", "out_of_view")
BASE = np.concatenate([np.repeat(KINDS, counts) for counts in (
    (46, 36, 46, 0, 0, 0), (20, 14, 20, 74, 0, 0), (36, 27, 36, 29, 77, 51)
)])
EXTRA = np.repeat(KINDS, (256, 128, 128, 128, 435, 461))
SEED = 71


class ScheduleC2Tests(unittest.TestCase):
    def test_a_and_b_match_the_original_per_clip_budget(self):
        old = np.stack([order(e, BASE, SEED) for e in range(1, 13)])
        a = mixed_plan(BASE, old, SEED, 1)
        b = mixed_plan(BASE, old, SEED, 4)
        self.assertEqual(a.shape, (12, 512))
        self.assertEqual(b.shape, (48, 512))
        np.testing.assert_array_equal(a, b[:12])
        np.testing.assert_array_equal(b, mixed_plan(BASE, old, SEED, 4))
        for cycle in np.split(b, 4):
            np.testing.assert_array_equal(np.sort(cycle.ravel()), np.sort(old.ravel()))
            for kind in KINDS:
                counts = (BASE[cycle] == kind).sum(axis=1)
                self.assertGreater(counts.min(), 0)
                self.assertLessEqual(np.ptp(counts), 1)
        self.assertFalse(np.array_equal(a, b[12:24]))

    def test_c_balances_each_update_and_covers_all_clips(self):
        kinds = np.concatenate([BASE, EXTRA])
        plan = balanced_plan(kinds, SEED)
        self.assertEqual(plan.shape, (48, 512))
        np.testing.assert_array_equal(plan, balanced_plan(kinds, SEED))
        for cycle in np.split(plan, 12):
            np.testing.assert_array_equal(np.sort(cycle.ravel()), np.arange(2048))
        batches = kinds[plan].reshape(-1, 8)
        for name in ("occlusion", "out_of_view"):
            self.assertTrue(np.all((batches == name).sum(axis=1) == 2))
        with self.assertRaises(ValueError):
            balanced_plan(kinds[:-1], SEED)

    def test_learning_rate_controls(self):
        for total, floor, warmup in ((768, 0., 38), (3072, 1e-5, 154)):
            rates = [learning_rate(k, total, floor) for k in range(1, total + 1)]
            self.assertAlmostEqual(rates[warmup - 1], 3e-4)
            self.assertEqual(rates[-1], floor)
            self.assertTrue(np.all(np.diff(rates[:warmup]) > 0))
            self.assertTrue(np.all(np.diff(rates[warmup-1:]) < 0))
            if total == 768:
                np.testing.assert_array_equal(rates, [learning_rate(k) for k in range(1, 769)])

    def test_prepare_reads_only_approved_splits(self):
        def prepare(arm, overlap=False):
            calls = []

            class FakeClips:
                def __init__(self, folder, capacity=None):
                    self.folder = folder
                    self.vis = np.zeros((capacity or 64, 1, 1), int)
                    self.seeds = set()

                def load(self, count, timeout=0, extra_folder=None, held_out=None):
                    calls.append((extra_folder or self.folder, count, held_out))
                    if extra_folder:
                        self.kinds = np.concatenate([BASE, EXTRA])
                        self.seeds.update(range(810000, 811536))
                    elif self.folder.name == "train":
                        self.kinds = BASE
                        self.seeds.update(range(730000, 730512))
                    else:
                        self.kinds = BASE[:64]
                        self.seeds.add(810000 if overlap else 740000)

                def summary(self):
                    return {}

            with patch.object(train_c2, "Clips", FakeClips), patch.object(train_c2, "save"), \
                    patch.object(Path, "read_text", return_value='{"train": {}, "val": {}}'), \
                    patch.object(Path, "exists", return_value=False), patch.object(np, "save"):
                _, _, plan = train_c2.prepare(arm, Path("unused"))
            return calls, plan

        original = [(train_c2.OLD / "train", 512, None), (train_c2.OLD / "val", 64, None)]
        for arm in "ABC":
            calls, plan = prepare(arm)
            extra = [(train_c2.NEW / "train", 2048, False)] if arm == "C" else []
            self.assertEqual(calls, original + extra)
            self.assertEqual(len(plan), 12 if arm == "A" else 48)
            self.assertEqual(set(plan.ravel()), set(range(2048 if arm == "C" else 512)))
        with self.assertRaises(RuntimeError):
            prepare("C", overlap=True)

    def test_extra_files_restart_at_zero_and_reject_reserved_material(self):
        clips = Clips(Path("original/train"), capacity=1)
        clips.kinds = ["mixed"] * 512
        extra = Path("extra/train")
        archive = MagicMock()
        archive.__enter__.return_value = {"seed": 810000, "fps": 15, "held_out": True}
        with patch.object(Path, "is_file", return_value=True), patch.object(np, "load", return_value=archive) as load:
            with self.assertRaisesRegex(ValueError, "material split"):
                clips.load(513, extra_folder=extra, held_out=False)
            load.assert_called_once_with(extra / "clip_0000.npz", allow_pickle=False)


if __name__ == "__main__":
    unittest.main()
