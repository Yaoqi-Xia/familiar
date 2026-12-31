"""Check cluster-level resampling and original 007-H/J score recovery on CPU."""
import json
import unittest

import numpy as np

if __package__:
    from . import score_k as k
else:
    import score_k as k


def sample(i, kind, n, pair=-1):
    xy = np.tile([90., 30.], (n+1, 1))
    anchor = xy.copy()
    anchor[1:, 0] = -1.
    source = dict(xy=xy, anchor=anchor, actions=np.zeros((n, 2)), fps=15, pair=pair, kind=kind)
    row = k.j.labels("test", i, source)
    stream = {}
    for a, scale in zip(k.ARMS, (4., 3., 2., 1.), strict=True):
        stream[a] = xy.copy()
        stream[a][1:, 0] += (i+1)*scale
        stream[a+"_valid"] = np.zeros(n+1, bool)
        stream[a+"_conf"] = np.zeros(n+1)
    return row, stream


class ScoreKTest(unittest.TestCase):
    def test_exact_rank_bootstrap_matches_direct_paired_resampling(self):
        rows = [dict(n=n, cluster=key) for n, key in ((2, 1), (5, 1), (7, 1), (4, -4), (10, -5))]
        rng = np.random.default_rng(7321)
        errors = {a: [rng.random(r["n"]) for r in rows] for a in k.ARMS}
        samples = k.p95_draws(rows, errors, repeats=153)
        draw = np.random.default_rng(k.h.SEED).integers(3, size=(153, 3), dtype=np.int32)
        for a, e in errors.items():
            clusters = [np.concatenate(e[:3]), e[3], e[4]]
            brute = [np.percentile(np.concatenate([clusters[i] for i in d]), 95) for d in draw]
            np.testing.assert_allclose(samples[a], brute, atol=1.e-12, rtol=0)

    def test_invalid_steps_triples_and_long_endpoints(self):
        cases = [sample(i, "matched", 20, pair=1) for i in range(3)]
        cases.extend([sample(3, "sleep", 1800), sample(4, "sleep", 450), sample(5, "loop", 450)])
        rows = [row for row, _ in cases]
        by_arm = {a: [k.prediction(row, data, a) for row, data in cases] for a in k.ARMS}
        stats, contrasts = k.compare(rows, by_arm)
        self.assertEqual(stats["D"]["invalid_n"], 2760)
        self.assertEqual(stats["D"]["triples"], 1)
        self.assertEqual(contrasts["D-C"]["clusters"], 4)
        self.assertAlmostEqual(contrasts["D-C"]["matched"]["delta"], -4./3.)
        self.assertEqual(contrasts["D-A"]["sleep120"]["delta"], -12.)
        self.assertEqual(contrasts["D-A"]["loop_end"]["delta"], -18.)
        self.assertEqual(contrasts["B-A"]["steps"], 2760)
        self.assertEqual(contrasts["D-A"]["exit"]["delta"], contrasts["D-A"]["delta"])
        self.assertIsNone(contrasts["C-B"]["origin_in"])
        self.assertEqual(stats["C"]["origin_in_n"], 0)
        json.dumps([stats, contrasts], allow_nan=False)

    def test_bad_streams_and_replay_tolerance(self):
        row, pred = sample(0, "loop", 96)
        original = k.prediction(row, pred, "A")
        altered = k.prediction(row, pred, "B")
        self.assertTrue(k.reproduce([original], [original])["within_tolerance"])
        self.assertEqual(k.reproduce([altered], [original])["max_component"], 1.)
        pred["A"][0, 1] += 1.
        for key, value in (("B_conf", np.zeros(96)), ("B_valid", np.full(97, 2)),
                           ("B", pred["A"]), ("B", pred["A"]*np.nan)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                k.prediction(row, {**pred, key: value}, "B")

    @unittest.skipUnless((k.h.OUT/"results.json").is_file(), "Requires archived H3 predictions")
    def test_archive_parity(self):
        saved = json.loads((k.h.OUT/"results.json").read_text(encoding="utf-8"))
        for split in k.h.SPLITS:
            items = []
            for i in range(k.j.COUNTS[split]):
                with np.load(k.paths.source(split, i)) as source:
                    row = k.j.labels(split, i, source)
                items.append(k.reference(split, i, row))
            stats, _ = k.j.summarize(items)
            expected = saved[split]["H3"]
            self.assertEqual({field: stats[field] for field in expected if field != "controls"},
                             {field: value for field, value in expected.items() if field != "controls"})

    @unittest.skipUnless((k.j.OUT/"eval"/"scores.json").is_file(), "Requires 007-J follow-up")
    def test_follow_up_parity(self):
        saved = json.loads((k.j.OUT/"eval"/"scores.json").read_text(encoding="utf-8"))
        items = []
        for i in range(k.j.COUNTS["fresh"]):
            with np.load(k.paths.path(k.j.OUT/"data"/"fresh", i)) as source:
                row = k.j.labels("fresh", i, source)
            items.append(k.reference("fresh", i, row))
        self.assertEqual(k.j.summarize(items)[0], saved["fresh"]["H3"])


if __name__ == "__main__":
    unittest.main()
