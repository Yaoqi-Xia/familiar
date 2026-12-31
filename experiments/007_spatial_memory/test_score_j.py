"""Unit tests and the optional locked H3 regression for 007-J scoring."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import score_j as j
else:
    import score_j as j


def clip(i=0, n=96, kind="exit", pair=-1):
    truth = np.column_stack((np.linspace(50, 220, n+1), np.full(n+1, 100.)))
    anchor = np.tile(truth[0], (n+1, 1))
    anchor[n//2+1:, 0] = -1.
    commands = np.zeros((n, 2))
    commands[:n//2] = .5
    labels = dict(fps=15, seed=898000+i, kind=kind, pair=pair,
                  xy=truth, anchor=anchor, actions=commands)
    return labels, dict(xy=truth[1:].copy(), conf=np.ones(n), valid=np.ones(n, dtype=bool))


class ScoreJTest(unittest.TestCase):
    def test_invalid_steps_count_and_anchor_exit_is_separate(self):
        labels, pred = clip()
        pred["xy"][48:, 0] += 12.
        pred["valid"][48:] = False
        row = j.prediction(j.labels("test", 0, labels), pred)
        stats, _ = j.summarize([row])
        self.assertEqual(stats["invalid_n"], 48)
        self.assertEqual(stats["n"], 96)
        self.assertEqual(stats["mean"], 6.)
        self.assertEqual(stats["exit"], 12.)
        self.assertEqual(stats["exit_growth"], 12.)
        self.assertEqual(stats["confidence"]["invalid_mean"], 12.)
        self.assertEqual(stats["step"], 12./96)

    def test_detect_malformed_streams(self):
        labels, pred = clip()
        row = j.labels("fresh", 0, labels)
        with self.assertRaises(ValueError):
            j.labels("fresh", 1, labels)
        for key, value in (("xy", labels["xy"]), ("xy", pred["xy"]*np.nan),
                           ("valid", pred["valid"]*2), ("conf", pred["conf"]*1.01)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                j.prediction(row, {**pred, key: value})

    def test_g_controls_and_archived_click_check(self):
        labels, pred = clip(kind="hold")
        truth = labels["xy"]
        labels.update(xy=np.repeat(truth[None], 4, axis=0), special="hold")
        row = j.labels("reg", 0, labels)
        pred["xy_A"] = pred["xy"].copy()
        with self.assertRaises(ValueError):
            j.prediction(row, pred)
        pred.update(xy_B=pred["xy"]+np.array([4., 0.]), xy_C=pred["xy"])
        stats, _ = j.summarize([j.prediction(row, pred)])
        self.assertAlmostEqual(stats["controls"]["B"]["mean"], 4.)
        self.assertEqual(stats["hold_n"], 48)
        old = dict(H3=truth.copy(), H3_valid=np.ones(97), H3_conf=np.ones(97))
        old["H3"][0, 0] += 10.
        with self.assertRaises(ValueError):
            j.prediction(row, old, archived=True)

    def test_paired_uses_matched_clusters_and_all_endpoints(self):
        with TemporaryDirectory(dir=Path.cwd()) as td:
            root = Path(td)
            for i in range(4):
                label, pred = clip(i, pair=1 if i < 3 else -1)
                j.paths.save(j.paths.path(root/"labels", i), **label)
                for arm, scale in (("A", 2.), ("C", 1.)):
                    shift = np.array([scale*(1+i), 0.])
                    j.paths.save(j.paths.path(root/arm/"fresh", i), **{**pred, "xy": pred["xy"]+shift})
            with patch.dict(j.COUNTS, fresh=4):
                report = j.score(root, ("C", "A"), ("fresh",), fresh_dir=root/"labels")
            json.dumps(report, allow_nan=False)
            stats = report["fresh"]["C"]
            self.assertEqual(stats["triples"], 1)
            self.assertAlmostEqual(stats["matched_miss"], 2.)
            contrast = report["contrasts"]["fresh"]["C-A"]
            self.assertEqual(contrast["clusters"], 2)
            self.assertEqual(contrast["steps"], 4*96)
            self.assertAlmostEqual(contrast["delta"], -2.5)
            self.assertAlmostEqual(contrast["reduction_pct"], 50.)
            self.assertAlmostEqual(contrast["matched"]["delta"], -4./3.)
            self.assertLess(contrast["ci95"][1], 0.)

    def test_sleep_and_loop_use_endpoints(self):
        rows = [dict(kind=k, n=n, cluster=i, exit=np.zeros(n, bool))
                for i, (k, n) in enumerate([("loop", 450), ("sleep", 450), ("sleep", 1800)])]
        right = [np.zeros(r["n"]) for r in rows]
        left = [np.arange(1, r["n"]+1) for r in rows]
        result = j.contrast(rows, left, right)
        self.assertEqual(result["loop_end"]["delta"], 450.)
        self.assertEqual(result["sleep120"]["delta"], 1800.)
        self.assertIsNone(result["reduction_pct"])

    @unittest.skipUnless((j.h.OUT/"results.json").is_file(), "Needs retained 007-H predictions")
    def test_original_h3_reconstruction(self):
        saved = json.loads((j.h.OUT/"results.json").read_text(encoding="utf-8"))
        with TemporaryDirectory(dir=Path.cwd()) as td:
            replay = j.score(Path(td), ("H3",), j.h.SPLITS)
        for split in j.h.SPLITS:
            original = saved[split]["H3"]
            self.assertEqual({key: replay[split]["H3"][key] for key in original}, original)
        self.assertEqual(replay["checks"]["H3"]["original_h"], saved["passed"]["H3"])


if __name__ == "__main__":
    unittest.main()
