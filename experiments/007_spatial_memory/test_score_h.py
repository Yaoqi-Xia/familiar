"""Synthetic paired and intervention checks plus an optional original 007-G score replay."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import score_h as score
else:
    import score_h as score


def sample(n=96, kind="exit", pair=-1):
    truth = np.stack([np.linspace(20., 212., n+1), np.full(n+1, 90.)], axis=1)
    anchor = np.tile(truth[0], (n+1, 1))
    if kind == "exit":
        anchor[n//2+1:, 0] = -1
    labels = dict(xy=truth, actions=np.zeros((n, 2)), anchor=anchor, pair=pair, kind=kind, fps=15)
    labels["actions"][:n//2] = 1.
    pred = {"switch": np.arange(n+1) == n//2+1}
    for arm in score.G + score.H:
        pred[arm] = truth.copy()
        pred[arm][n//2+1:, 1] += 10.
        if arm in score.H:
            pred[arm+"_conf"] = np.ones(n+1)
            pred[arm+"_valid"] = np.arange(n+1) <= n//2
    pred["erase"], pred["noread"] = pred["H4"].copy(), pred["H4"].copy()
    pred["erase"][n//2+1:, 1] += 2.
    return labels, pred


def regression(labels, pred, old, name, idx):
    for arm in score.H:
        for j, case in enumerate("ABC"):
            pred[arm+"_"+case] = old["G3"][idx, j]
    return score.collect(name, idx, labels, pred, old)


class ScoreTest(unittest.TestCase):
    def test_inactive_steps_count_and_exit_windows(self):
        labels, pred = sample()
        row = score.collect("test", 0, labels, pred)
        result, errors = score.summarize([row], "H4")
        self.assertEqual(result["n"], 96)
        self.assertEqual(result["valid"], .5)
        self.assertEqual(result["mean"], 5.)
        self.assertEqual(result["within5"], .5)
        self.assertEqual(result["confidence"]["invalid_mean"], 10.)
        self.assertEqual(result["confidence"]["brier"], .5)
        self.assertEqual(result["exit_n"], 48)
        self.assertEqual(result["exit"], 10.)
        self.assertEqual(result["exit_growth"], 10.)
        self.assertEqual(result["step"], 10./96)
        self.assertEqual(result["switch95"], 10.)
        self.assertEqual(result["angle45"], 95./96)
        self.assertEqual(result["hold"], None)
        self.assertEqual(result["far_n"], 32)
        ablation = score.interventions([row], {"H4": errors})
        self.assertEqual(ablation["erase"]["baseline"], 10.)
        self.assertEqual(ablation["erase"]["delta"], 2.)
        self.assertEqual(ablation["erase"]["displacement"], 2.)
        self.assertEqual(ablation["noread"]["delta"], 0.)

    def test_hold_when_motion_finishes_and_no_restart(self):
        labels, pred = sample(kind="hold")
        labels["actions"][65] = 1.
        row = score.collect("test", 0, labels, pred)
        result = score.summarize([row], "H2")[0]
        self.assertEqual(result["hold_n"], 30)
        self.assertEqual(result["hold"], 10.)
        self.assertIsNone(result["exit"])
        self.assertIsNone(result["exit_growth"])
        self.assertNotIn("switch95", result)

    def test_stationary_prediction_fails_direction(self):
        labels, pred = sample()
        pred["H1"][:] = pred["H1"][0]
        result = score.summarize([score.collect("test", 0, labels, pred)], "H1")[0]
        self.assertEqual(result["angle45"], 0.)
        self.assertEqual(result["active"], 96)

    def test_fail_closed_on_malformed_predictions(self):
        for key, step, value in (("H1", 0, 120.), ("H2", 15, np.nan), ("H3_conf", 15, 1.1),
                                 ("erase", 48, 0.)):
            labels, pred = sample()
            pred[key][step] = value
            with self.assertRaises((AssertionError, ValueError)):
                score.collect("test", 0, labels, pred)

    def test_matched_triples(self):
        rows = [score.collect("test", i, *sample(kind="matched", pair=10)) for i in range(3)]
        rows[1]["xy"]["H1"][-1] += [3., 0.]
        rows[2]["xy"]["H1"][-1] += [0., 4.]
        self.assertEqual(score.matched(rows, "H1"), (4., 1))
        rows[2]["truth"][-1, 0] += 1.
        with self.assertRaises(ValueError):
            score.matched(rows, "H1")

    def test_bootstrap_preserves_clusters_and_variable_lengths(self):
        rows = [dict(cluster=k) for k in (1, 1, 1, -4)]
        right = [np.zeros(10), np.zeros(10), np.zeros(10), np.zeros(30)]
        left = [right[0]+2., right[1]+4., right[2]-3., right[3]+3.]
        estimated = score.paired(rows, left, right, repeats=1000)
        self.assertEqual(estimated["clusters"], 2)
        self.assertEqual(estimated["steps"], 60)
        self.assertEqual(estimated["delta"], 2.)
        self.assertEqual(estimated["ci95"], [1., 3.])

    def test_end_to_end_payload(self):
        def fake_read(out, name):
            if name == "long":
                return [score.collect(name, i, *sample(n, kind))
                        for i, (n, kind) in enumerate(((450, "exit"), (900, "loop"), (1800, "sleep")))]
            if name.startswith("reg"):
                rows = []
                for i, key in enumerate(("hold", "loop")):
                    labels, pred = sample(kind=key)
                    labels["special"] = key
                    labels["xy"] = np.repeat(labels["xy"][None], 4, axis=0)
                    old = {arm: np.tile(pred["G3"], (2, 4, 1, 1)) for arm in score.G + ("G1",)}
                    rows.append(regression(labels, pred, old, name, i))
                return rows
            return [score.collect(name, i, *sample(kind="matched", pair=0)) for i in range(3)] + [
                score.collect(name, 3, *sample())]

        with TemporaryDirectory(dir=Path.cwd()) as folder, patch.object(score, "read", fake_read), \
                redirect_stdout(io.StringIO()):
            out = Path(folder)
            (out / "locked.json").write_text('{"winner":"H4"}')
            report = score.score(out)
            self.assertEqual(json.loads((out/"results.json").read_text()), report)
            self.assertEqual(report["long"]["H3"]["n"], 3150)
            self.assertEqual(report["long"]["H4"]["seconds"]["120"]["sleep_end"], 10.)
            self.assertFalse(report["passed"]["H4"]["erase"])
            self.assertIsNone(report["passed"]["H3"]["erase"])
            self.assertEqual(report["contrasts"]["test"]["H4-G3"]["exit"]["clusters"], 1)

    @unittest.skipUnless((score.OLD / "test.npz").exists(), "Requires the original G predictions")
    def test_original_g_reconstruction(self):
        with np.load(score.OLD / "test.npz") as f:
            old = {arm: f[arm] for arm in score.G + ("G1",)}
        rows = []
        for i in range(len(old["G3"])):
            _, pred = sample()
            pred.update({arm: old[arm][i, 3] for arm in score.G})
            pred.update({arm: old["G3"][i, 3] for arm in score.H})
            with np.load(score.source("reg", i)) as labels:
                rows.append(regression(labels, pred, old, "reg", i))
        archive = json.loads((score.OLD / "results.json").read_text())["test"]
        for arm in score.G:
            got = score.summarize(rows, arm)[0]
            expected = archive[arm]
            for key in ("mean", "step", "p95", "angle45", "within5", "end"):
                self.assertAlmostEqual(got[key], expected["D"][key], delta=.0001)
            self.assertAlmostEqual(got["controls"]["C"]["mean"], expected["C"]["mean"], delta=.0001)
            self.assertAlmostEqual(got["hold"], expected["stopped_mean"], delta=.0001)
            self.assertAlmostEqual(got["loop_end"], expected["loop"]["end"], delta=.0001)


if __name__ == "__main__":
    unittest.main()
