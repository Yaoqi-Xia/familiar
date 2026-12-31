"""Independent checks of the causal projection, player state and locked 007-G outputs."""

import json
import unittest

import numpy as np
import torch

if __package__:
    from . import body_f, joint_g, landmarks_g, score_g, vision_g as v
else:
    import body_f, joint_g, landmarks_g, score_g, vision_g as v


class Geometry(unittest.TestCase):
    def test_transport(self):
        torch.manual_seed(1)
        q = torch.randn(4, 8, 2)
        m = torch.randn(4, 2, 3)
        ref = torch.randn(4, 2)
        a = body_f.Body.project(q, m, ref)
        b = joint_g.transport(q, m.reshape(4, 1, 6), ref[:, None])
        torch.testing.assert_close(a,b)

    def test_multitrack_motion(self):
        base = np.array([[300,180],[220,110],[380,110],[220,250],[380,250]],dtype="f")
        delta = np.arange(10, dtype="f")[None,:,None,None]*np.array([3.,-4.])
        points = base[None,None]+delta
        offset = np.zeros((1,10,2))
        one = points[:,:,0]
        pred, center, gain = landmarks_g.warp(points, np.ones((1,10,5)), offset, one)
        self.assertGreater(gain.mean(),.9)
        np.testing.assert_allclose(pred,one,atol=1.e-5)
        np.testing.assert_allclose(center,one,atol=1.e-5)
        points[:, :, 1:] = points[:, :, :1]
        _, _, gain = landmarks_g.warp(points, np.ones((1,10,5)), offset, one)
        self.assertEqual(gain.sum(),0)

    def test_scoring(self):
        truth = np.array([[[0.,0],[1.,0],[1.,1],[2.,1]]])
        self.assertEqual(score_g.metrics(truth,truth)["angle45"],1.)
        pred = truth.copy()
        pred[:,1:,0] += 2
        s = score_g.metrics(pred,truth)
        self.assertEqual(s["mean"],2)
        self.assertAlmostEqual(s["step"],2/3)


@unittest.skipUnless((v.OUT/"cache/val/group_0000.npz").exists(), "Requires the G validation cache")
class JointChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v.prepare()
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        with np.load(v.OUT/"cache/val/group_0000.npz") as f:
            cls.val = dict(f)
        with np.load(v.DATA/"val/group_0000.npz") as f:
            cls.rgb = f["rgb"][:13]
        cls.vision = v.Vision(cls.device)

    @torch.inference_mode()
    def test_original_f_paths(self):
        actions = self.vision.tensor(self.val["actions"][None])
        slots = self.vision.tensor(self.val["slots"][None])
        click = self.vision.tensor(self.val["xy"][0,:1])
        first = self.vision.tensor(body_f.resize(self.rgb[0])[None])
        tokens, ref = body_f.encode(self.vision.net, first, click)
        for key, arm in (("F1","G2"), ("F2","G1"), ("F2","G3")):
            net = self.vision.bodies[key]
            actual = net.rollout(net.begin(tokens,ref,click),click,actions)[0]
            feat = self.vision.tensor(self.val[key][None,:1]).expand(-1,97,-1)
            model = joint_g.Joint(arm, net).to(self.device).eval()
            tested = model(feat, slots, actions)[0]
            torch.testing.assert_close(actual, tested, atol=.01, rtol=0)

    @torch.inference_mode()
    def test_original_tracker(self):
        # Compare the shared implementation to the unmodified C.forward and E3 refiner.
        click = self.val["xy"][0,0][None]
        rgb = self.rgb[:6]
        net = self.vision
        tested = net.clips(rgb[None], click)["points"][0,:,0]
        im = net.tensor(np.stack([body_f.resize(x) for x in rgb])).float()
        im = torch.nn.functional.pad(im.permute(0,3,1,2)/127.5-1, (0,0,49,49), value=-1)
        q = (net.tensor(click[:,None])+.5)*.35-.5
        q[...,1] += 49.
        values, _ = net.net(im[None],q)
        xy, _ = net.obj.decode(values)
        xy[...,1] -= 49
        xy = ((xy+.5)/.35-.5)[0]
        gray = [v.cv2.cvtColor(x, v.cv2.COLOR_RGB2GRAY) for x in rgb]
        ref = v.crops(gray[:1],click[None],64)
        search = v.crops(gray,xy.cpu().numpy(),160)
        result = net.refiner(net.tensor(np.repeat(ref,len(rgb),0)),net.tensor(search))
        exact = xy[:,0]+v.correction(result)
        np.testing.assert_allclose(tested[1:],exact[1:].cpu().numpy(),atol=.003)

    @torch.inference_mode()
    def test_no_future(self):
        x = self.vision.tensor(self.val["F2"][None])
        a = self.vision.tensor(self.val["actions"][None])
        slots = self.vision.tensor(self.val["slots"][None])
        f2 = self.vision.bodies["F2"]
        model = joint_g.Joint("G3",f2).to(self.device)
        model.delta.weight.uniform_(-.02,.02)
        full = model(x,slots,a)[0]
        short = model(x[:,:21],slots,a[:,:20])[0]
        torch.testing.assert_close(full[:,:20],short,atol=.002,rtol=0)
        stopped = model(x,slots,torch.zeros_like(a))[0]
        torch.testing.assert_close(stopped,x[:,1:,:2])

    @unittest.skipUnless((v.OUT/"locked.json").is_file(), "Requires the frozen G networks")
    @torch.inference_mode()
    def test_player_step_matches_clip(self):
        for arm in v.ARMS:
            player = joint_g.Player(v.OUT,arm)
            click = self.val["xy"][0,0]
            player.reset(self.rgb[0],click)
            predicted = [player.step(frame, a)[0] for frame,a in zip(self.rgb[1:],self.val["actions"])]
            inputs = self.vision.clips(self.rgb[None],click[None])
            feat = self.vision.tensor(inputs[player.key])
            slots = self.vision.tensor(inputs["slots"])
            actions = self.vision.tensor(self.val["actions"][None,:len(predicted)])
            batch = player.model(feat,slots,actions)[0].cpu().numpy()[0]
            np.testing.assert_allclose(predicted,batch,atol=.04,rtol=0)

    @unittest.skipUnless((v.OUT/"locked.json").is_file(), "Requires the frozen G networks")
    def test_selection(self):
        lock = json.loads((v.OUT/"locked.json").read_text())
        self.assertEqual(lock["sources"],v.sources())
        rows = {}
        for arm in v.ARMS[2:]:
            history = json.loads((v.OUT/(arm+".json")).read_text())
            rows[arm] = history
            self.assertEqual(history[-1]["update"],4000)
            expected = min((r for r in history if "val" in r and r["update"]>2000),
                           key=lambda row:row["val"]["score"])
            self.assertEqual(expected["update"],lock[arm]["update"])
            self.assertEqual(body_f.digest(v.OUT/(arm+".pt")),lock[arm]["sha256"])
        self.assertEqual(rows["G3"][:20],rows["G4"][:20])
        self.assertEqual(lock["winner"],min(v.ARMS[2:],key=lambda a:lock[a]["score"]))


@unittest.skipUnless((v.OUT/"results.json").is_file(), "Requires final predictions")
class ScoreArchive(unittest.TestCase):
    def test_joint_scores(self):
        report = json.loads((v.OUT/"results.json").read_text())
        for split in ("test", "long"):
            n = v.SIZES[split]
            steps = 96 if split == "test" else 450
            labels = []
            for i in range(n):
                with np.load(v.DATA/split/f"group_{i:04d}.npz") as scene:
                    labels.append(scene["xy"])
            truth = np.stack(labels)
            with np.load(v.OUT/(split+".npz")) as archive:
                for arm in score_g.NAMES:
                    points = archive[arm]
                    self.assertEqual(points.shape, (n,4,steps+1,2))
                    np.testing.assert_allclose(points[:,:,0], truth[:,:,0], atol=.001)
                    delta = points[:,3,1:] - truth[:,3,1:]
                    d = np.hypot(delta[...,0],delta[...,1])
                    self.assertAlmostEqual(float(d.mean()),report[split][arm]["D"]["mean"],places=4)
                    self.assertAlmostEqual(float(np.percentile(d,95)),report[split][arm]["D"]["p95"],places=4)
                for arm in v.ARMS[2:]:
                    p = archive[arm+"_conf"]
                    self.assertTrue(((p>=0) & (p<=1)).all())
                if split == "test" and (v.OUT/"two_views.npz").is_file():
                    with np.load(v.OUT/"two_views.npz") as ctrl:
                        np.testing.assert_allclose(ctrl["full"],archive["G3"][:,3,12::12],atol=.002)
                        np.testing.assert_allclose(ctrl["truth"],truth[:,3,12::12],atol=.001)


if __name__ == "__main__":
    unittest.main()
