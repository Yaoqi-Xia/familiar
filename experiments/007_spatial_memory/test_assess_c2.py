"""CPU checks for the validation lock, paired differences and visibility accounting."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import assess_c2
from metrics import formal_score


class AssessmentTests(unittest.TestCase):
    def test_unfinished_training_aborts_before_data_access(self):
        with patch.object(assess_c2, "BASELINE", Path("mock")), \
                patch.object(assess_c2, "read", side_effect=FileNotFoundError), \
                patch.object(assess_c2, "load_groups") as groups, \
                patch("sys.argv", ["assess_c2.py", "--out", "mock"]):
            with self.assertRaises(FileNotFoundError):
                assess_c2.main()
        groups.assert_not_called()

    def test_scene_pairing_and_sign(self):
        count = np.array([2, 4, 1])
        a = (np.array([8., 12., 2.]), count)
        b = (a[0] - count * 2, count)
        result = assess_c2.paired_difference(a, b)
        self.assertEqual(result["improved_scenes"], 3)
        self.assertEqual(result["delta_px640"], -2.)
        self.assertEqual(result["scene_bootstrap_95"], [-2., -2.])
        with self.assertRaises(AssertionError):
            assess_c2.paired_difference(a, (b[0], count[::-1]))

    def test_always_visible_is_not_correct_hiding(self):
        xy = np.zeros((1, 4, 2, 2))
        truth = np.array([[[0, 0], [1, 2], [0, 2], [0, 0]]])
        record = formal_score(xy, truth, xy, np.zeros_like(truth))
        row = assess_c2.row("A", "test", record)
        self.assertEqual((row["visible"], row["occluded"], row["out_of_view"]), (1., 0., 0.))
        self.assertEqual((row["occluded_shown"], row["outside_shown"]), (1, 2))
        self.assertEqual((row["recovered"], row["events"]), (2, 2))


if __name__ == "__main__":
    unittest.main()
