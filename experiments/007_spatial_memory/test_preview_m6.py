"""Reproducible 007-M6 clip selection and native-frame timing."""
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import preview_m6 as preview
else:
    import preview_m6 as preview


def example(n=9):
    target = np.column_stack([100.+np.arange(n+1), np.full(n+1, 120.)])
    data = dict(target=target, distance=np.linspace(0., 6., n), size=np.full(n+1, 24.),
                inv=np.tile(np.eye(3), (n+1, 1, 1)), length_m=1., cluster=1, seed=121,
                kind="loop", accept=np.zeros(n, bool), confirmed=np.zeros(n, bool))
    data.update({k: np.ones(n, bool) for k in ("inside", "birth_inside", "safe")})
    data.update({k: target.copy() for k in "AWBCD"})
    return data


class SwitchReplayTests(unittest.TestCase):
    def test_slow_motion_repeats_all_original_frames(self):
        for clip in preview.STRESS:
            ticks = clip.ticks()
            self.assertEqual(len(ticks), 150)
            np.testing.assert_equal(ticks[::2], np.arange(clip.first, clip.last+1))
            np.testing.assert_equal(ticks[::2], ticks[1::2])
        self.assertIn(preview.POSTER[2], preview.STRESS[1].ticks())

    def test_speed_preserves_full_duration(self):
        for steps in (450, 900, 1800):
            ticks = preview.Clip("r6", 34, "test", 1, steps).ticks()
            self.assertEqual(len(ticks), 150)
            self.assertEqual(ticks[-1], steps)
            self.assertTrue((np.diff(ticks) == steps//150).all())

    def test_first_step_and_reference_state_include_previous_context(self):
        data = example()
        data["W"][2:, 0] += 22.
        data["accept"][0] = data["confirmed"][0] = True
        row = preview.read(data, preview.Clip("long", 41, "test", 2, 6, 1))
        np.testing.assert_equal(row["step"][1], [22., 0., 0., 0., 0.])
        self.assertTrue(row["previous"][0])
        self.assertFalse(row["confirmed"].any())
        self.assertTrue(row["trusted"].all())
        np.testing.assert_equal(row["spawn"], np.tile(data["target"][0], (5, 1)))
        np.testing.assert_equal(row["target"], data["target"][2:7])

    def test_sparse_groups_use_a_only_with_lower_index_tie_break(self):
        rows = {}
        for idx, err in [(3, 1.), (18, 6.), (20, 15.), (38, 10.), (42, 8.)]:
            row = example()
            row["A"][1:, 1] += err
            del row["D"]
            if idx == 42:
                row["safe"][2] = False
            rows[Path(f"group_{idx:04d}.npz")] = row
        with patch.object(Path, "glob", return_value=rows), patch.object(
                np, "load", side_effect=lambda p: nullcontext(rows[p])):
            clip = preview.representative(Path("."), "r6", "test", 4., 6.)
        self.assertEqual(clip.index, 18)
        self.assertEqual(clip.candidates, 4)
        self.assertEqual(clip.median_a_px, 8.)


if __name__ == "__main__":
    unittest.main()
