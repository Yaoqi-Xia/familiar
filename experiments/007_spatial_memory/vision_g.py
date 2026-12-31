"""007-G shared, frozen RGB processing. No scene model or camera calibration is required."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import body_f
    from .network import sample
    from .objective import Objective
    from .refiner_e import Refiner, correction
else:
    import body_f
    from network import sample
    from objective import Objective
    from refiner_e import Refiner, correction


ROOT = body_f.ROOT
DATA = ROOT / "data_g"
OUT = ROOT / "joint_20261227"
E3 = ROOT / "refine_20261227" / "E3" / "step_3500.pt"
E_HASH = "3875410c2f4e62e55e44af2284f4c4953bd8c999894bf35ac3083fde67e3e618"
SIZES = dict(train=512, val=64, test=128, long=32)
ARMS = ("G0", "G1", "G2", "G3", "G4")
PROTOCOL = "g1-20261227"


def sources():
    paths = [body_f.C_PATH, E3, body_f.OUT/"F1.pt", body_f.OUT/"F2.pt"]
    actual = [body_f.digest(p) for p in paths]
    lock = json.loads((body_f.OUT / "locked.json").read_text())
    if actual != [body_f.C_HASH, E_HASH, lock["F1"]["sha256"], lock["F2"]["sha256"]]:
        raise ValueError("G requires the locked C, E3, F1 and F2 networks")
    return dict(zip(("C", "E3", "F1", "F2"), actual))


def prepare():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False


def reference(net, fine, tokens, click):
    q = (click + .5) * .35 - .5
    q[..., 1] += 49.
    grid = sample(net.coords.expand(len(click), -1, -1, -1), q)
    coarse = sample(tokens.transpose(1, 2).reshape(-1, 192, 14, 14), q)
    return net.initializer(torch.cat([sample(fine, q), coarse, grid], -1))


def landmarks(frame, center):
    """Pick one distinct textured location per quadrant near the click, using only first RGB."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    scores = cv2.cornerMinEigenVal(gray, 5)
    x, y = np.rint(center).astype(int)
    coords = [center]
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        xs = np.clip(x + sx * np.arange(24, 117), 10, 629)
        ys = np.clip(y + sy * np.arange(20, 88), 10, 349)
        patch = scores[np.ix_(ys, xs)]
        iy, ix = np.unravel_index(np.argmax(patch), patch.shape)
        coords.append([xs[ix], ys[iy]])
    return np.array(coords, np.float32)


def crops(images, points, size):
    return np.stack([cv2.getRectSubPix(gray, (size, size), (float(x), float(y)))
                     for gray, positions in zip(images, points) for x, y in positions])


def body_context(net, tokens, ref, click):
    """Re-read the current view at the predicted anchor. Match F's original begin()."""
    initial = torch.cat([ref, net.slots.expand(len(click), -1, -1)], 1)
    for block in net.memory:
        initial = block(initial, block.project(tokens[:, None])[0])
    off = click - net.center
    layout = net.layout(net.compress(tokens).flatten(1))
    c = net.context(torch.cat([initial[:, 0], initial[:, 1:].mean(1), layout, off/180], 1))
    return c, initial[:, 1:]


def coefficients(net, c, off):
    a, b, d, e, f, g = net.geometry(c).float().tanh().unbind(-1)
    s = (1 + .45*a) * (1 + .0022*off[..., 1])
    return torch.stack([torch.full_like(a, 4.), 1.6*b, .0035*f, 1.6*d, -3 + e,
                        .007 + .004*g], -1) * s[..., None]


class Vision:
    """One observation stream per clip. Temporal memory is kept only in the supplied carry."""

    def __init__(self, device="cuda", bodies=("F1", "F2")):
        self.hashes = sources()
        self.device = device
        self.net = body_f.source(device)
        self.obj = Objective(torch.ones(3)).to(device)
        self.refiner = Refiner().eval().requires_grad_(False)
        self.refiner.load_state_dict(torch.load(E3, map_location="cpu", weights_only=True))
        self.refiner.to(device, memory_format=torch.channels_last)
        self.bodies = {name: body_f.restore(self.net, body_f.OUT, name).requires_grad_(False)
                       for name in bodies}

    def tensor(self, a):
        return torch.as_tensor(a, device=self.device)

    def initialize(self, rgb, start, multi):
        clicks = (np.stack([landmarks(image, xy) for image, xy in zip(rgb, start)])
                  if multi else np.asarray(start, dtype=np.float32)[:, None])
        gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in rgb]
        template = self.refiner.template(self.tensor(crops(gray, clicks, 64)))
        return self.tensor(clicks), template, None

    @torch.inference_mode()
    def observe(self, rgb, carry):
        """Input B x T clean RGB, with C's carry passed across chunks. Time is never pooled."""
        click, template, memory = carry
        net = self.net
        b, n = click.shape[:2]
        t = rgb.shape[1]
        frames = rgb.reshape(-1, 360, 640, 3)
        shrunk = np.stack([body_f.resize(f) for f in frames])
        image = self.tensor(shrunk).float().permute(0, 3, 1, 2) / 127.5 - 1.
        fine, tokens = net.encoder(F.pad(image, (0, 0, 49, 49), value=-1))
        vision = tokens.reshape(b, t, 196, 192)
        first = memory is None
        if first:
            ref = reference(net, fine[::t], tokens[::t], click)
            state = torch.cat([ref.reshape(b*n, 1, 192), net.slots.expand(b*n, -1, -1)], 1)
        else:
            state, ref = memory
        kvs = [block.project(vision) for block in net.memory]
        agents = []
        for j in range(t):
            for block, kv in zip(net.memory, kvs):
                state = block(state, kv[j])
            agents.append(state[:, 0].reshape(b, n, 192))
        raw = net.render(fine, vision, torch.stack(agents, 1), ref)
        xy, _ = self.obj.decode(raw)
        xy[..., 1] -= 49
        xy = (xy+.5)/.35-.5
        centers = xy.reshape(b*t, n, 2).cpu().numpy()
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        crop = crops(gray, centers.clip([0, 0], [639, 359]), 160)
        desc = template.reshape(b, n, 36, 64)[:, None].expand(-1, t, -1, -1, -1)
        values = self.refiner.locate(desc.reshape(b*t*n, 36, 64), self.tensor(crop))
        valid = ((xy >= 0) & (xy <= xy.new_tensor([639, 359]))).all(-1)
        pts = xy + valid[..., None] * correction(values).view_as(xy)
        conf = values[-1].sigmoid().reshape_as(valid) * valid
        visible = raw[2].softmax(-1)[..., 0]
        if first:
            pts[:, 0] = click
            conf[:, 0] = visible[:, 0] = 1
        result = dict(points=pts, gates=conf)
        anchor = pts[:, :, 0].reshape(-1, 2)
        current = reference(net, fine, tokens, anchor[:, None])
        for name, body in self.bodies.items():
            c, slots = body_context(body, tokens, current, anchor)
            m = coefficients(body, c, anchor-body.center)
            packed = torch.cat([anchor, conf[..., 0].reshape(-1, 1), visible[..., 0].reshape(-1, 1), m, c], -1)
            result[name] = packed.reshape(b, t, -1)
            if first and name == "F2":
                result["slots"] = slots[::t].contiguous()
        return result, (click, template, (state, ref))

    @torch.inference_mode()
    def clips(self, rgb, start, multi=False):
        carry = self.initialize(rgb[:, 0], start, multi)
        parts = {}
        chunks = max(1, (32 if multi else 64)//len(rgb))
        for i in range(0, rgb.shape[1], chunks):
            values, carry = self.observe(rgb[:, i:i+chunks], carry)
            for k, v in values.items():
                parts.setdefault(k, []).append(v)
        return {key: torch.cat(v, 1).cpu().numpy() for key, v in parts.items()}
