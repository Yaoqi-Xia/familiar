"""Geometry, labels, state isolation and real locked-player replays for 007-F5."""

import json
import unittest

import numpy as np
import torch

if __package__:
    from . import body_f as b, cases_f5 as c, infer_f5 as runner, probe_f5
else:
    import body_f as b
    import cases_f5 as c
    import infer_f5 as runner
    import probe_f5


@unittest.skipUnless((c.OUT / "trials.npz").exists(), "Run F5 inference first")
class FrozenTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with np.load(c.OUT / "cases.npz") as f:
            cls.cases = dict(f)
        with np.load(c.OUT / "trials.npz") as f:
            cls.trials = dict(f)
        with np.load(c.OUT / "reset.npz") as f:
            cls.reset = dict(f)

    def test_isolation(self):
        frozen = json.loads((c.OUT / "frozen.json").read_text())
        self.assertEqual(frozen["before"], frozen["after"])
        self.assertEqual(runner.hashes(b.OUT), frozen["before"])
        np.testing.assert_equal(self.cases["seed"], 875000 + np.arange(192))
        self.assertEqual((self.cases["rig"] == "fixed").sum(), 48)
        self.assertTrue(all(np.isfinite(arr).all() for arr in self.trials.values()))

    def test_contacts(self):
        # Backproject every stored pixel using camera axes independent of the H computation.
        camera = []
        for i in range(192):
            with np.load(c.DATA / f"scene_{i:04d}.npz") as f:
                camera.append(tuple(f[k] for k in ("safe_mask", "eye", "axes", "focal")))
        for kind in ("grid", "dist", "pixels", "path", "reset"):
            shape, _, first, a, y = c.sequence(self.cases, kind)
            self.assertLessEqual(np.linalg.norm(a, axis=-1).max(), 1.00001)
            points = np.concatenate([first[:, None], y], axis=1).astype(float)
            for index, uv in enumerate(np.split(points, len(camera))):
                safe, eye, axes, focal = camera[index]
                pix = uv.reshape(-1, 2)
                self.assertTrue(c.valid(safe, pix).all(), (kind, index))
                ray = np.column_stack(((pix - [319.5, 179.5]) / [focal, -focal], -np.ones(len(pix)))) @ axes.T
                world = (eye - ray * (eye[2]/ray[:, 2:]))[:, :2].reshape(uv.shape)
                cmds = a[index*len(uv):(index+1)*len(uv)]
                np.testing.assert_allclose(np.diff(world, axis=1), cmds*.01, atol=1e-6, rtol=0)

    def test_matching(self):
        for name, sizes in (("dist", c.CM), ("pixels", c.PX), ("path", c.LENGTH)):
            shape, ids, xy, a, gt = c.sequence(self.cases, name)
            final = gt[:, -1].reshape(*shape, 2)
            self.assertLess(np.ptp(final, axis=2).max(), 1.e-4)
            distance = (np.linalg.norm(xy-gt[:, -1], axis=-1) if name == "pixels"
                        else np.linalg.norm(a, axis=-1).sum(1))
            np.testing.assert_allclose(distance.reshape(shape), np.broadcast_to(sizes, shape), atol=.0002)
            if name == "path":
                self.assertLess(np.ptp(xy.reshape(*shape, 2), axis=2).max(), .0001)
                self.assertLess(np.ptp(a.reshape(*shape, -1, 2)[:, :, :, -10:], axis=2).max(), 1e-6)
        shape, _, xy, a, _ = c.sequence(self.cases, "grid")
        self.assertEqual(shape, (192, 8, 9))
        self.assertEqual(np.ptp(a.reshape(*shape, -1, 2), axis=2).max(), 0.)
        self.assertEqual(np.ptp(xy.reshape(*shape, 2), axis=1).max(), 0.)

    def test_event_order_and_errors(self):
        pred, truth, events = (self.reset[k] for k in ("pred", "truth", "events"))
        self.assertFalse(events[..., (0, -1)].any())
        self.assertFalse(events[..., 0, :].any())
        np.testing.assert_equal(events[..., 1, :], events[..., 2, :])
        np.testing.assert_equal(events[..., 3, :], events[..., 4, :])
        self.assertTrue(events[..., 1, 10:160:10].all())
        self.assertTrue((events[..., 1, :].sum(-1) == 15).all())
        np.testing.assert_allclose(pred[..., 1, :11, :], pred[..., 2, :11, :], atol=.001)
        actual = np.linalg.norm(pred[..., 1:, :] - truth[None, :, :, None, 1:, :], axis=-1)
        np.testing.assert_allclose(actual, self.trials["reset"], atol=.0001, rtol=0)
        np.testing.assert_allclose(self.trials["reset"][..., 0, 39], self.trials["dist"][..., -1], atol=.001)
        np.testing.assert_allclose(self.trials["grid"][..., 1, 1], self.trials["path"][..., 0], atol=.001)
        anchor = pred[..., 3, 0, :].copy()
        for t in range(1, 160):
            current = pred[..., 3, t, :]
            d = np.linalg.norm(current-anchor, axis=-1)
            switch = events[..., 3, t]
            self.assertTrue((abs(d[switch != (d >= 50.)] - 50.) < .0001).all())
            anchor[switch] = current[switch]

    def test_batch_vs_original_players(self):
        # Independent single-player execution, including actual resets via body_f.Player.
        s, d = 42, 5
        with np.load(c.DATA / f"scene_{s:04d}.npz") as f:
            rgb = f["rgb"]
        truth = self.reset["truth"][s, d]
        for m, arm in enumerate(runner.ARMS):
            player = b.Player(b.OUT, arm)
            for j, policy in enumerate(runner.POLICIES):
                player.reset(rgb, truth[0])
                history = [truth[0]]
                for t in range(1, 161):
                    action = c.DIRECTIONS[d] * (-1 if ((t-1)//40) % 2 else 1)
                    pos = player.step(action)
                    history.append(pos)
                    if self.reset["events"][m, s, d, j, t]:
                        player.reset(rgb, truth[t] if policy.startswith("oracle") else pos)
                np.testing.assert_allclose(history, self.reset["pred"][m, s, d, j], atol=.005, rtol=0)

    def test_grid_probe(self):
        anchors, targets = probe_f5.geometry_f5.geometry()
        offsets = np.vstack([anchors, targets])
        cmd = probe_f5.commands(offsets)
        np.testing.assert_allclose(cmd.sum(1)*.01, offsets, atol=1.e-6)
        self.assertLessEqual(np.linalg.norm(cmd, axis=-1).max(), 1.00001)
        with np.load(c.OUT / "probe.npz") as f:
            for arm in runner.ARMS:
                np.testing.assert_allclose(f[arm+"_references"][:, 4], f["click"], atol=.0001)
                self.assertTrue(np.isfinite(f[arm]).all())
            np.testing.assert_allclose(f["F1"][0], f["F1"][2], atol=.001)


if __name__ == "__main__":
    unittest.main()
