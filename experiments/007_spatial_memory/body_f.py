"""007-F fixed-camera logical body. No renderer or simulator dependency."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .network import Tracker, sample
else:
    from network import Tracker, sample

ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
OUT = ROOT / "body_20261227"
DATA = ROOT / "data_f"
ARMS = ("F0", "F1", "F2", "F3", "F4")
C_PATH = ROOT / "c2_20261226" / "C" / "epoch_48.pt"
C_HASH = "3a64a4935f80b730766c76cd50b251e15073def3d8cd0df31db2aa6f26cf1146"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(device):
    if digest(C_PATH) != C_HASH:
        raise RuntimeError("Expected the locked 007-C2 C checkpoint")
    net = Tracker()
    net.load_state_dict(torch.load(C_PATH, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).to(device)


def resize(image):
    return cv2.resize(image, (224, 126), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def encode(net, resized, click):
    """The RGB frame and contact are both observed once, before action 0."""
    image = F.pad(resized.float().permute(0, 3, 1, 2) / 127.5 - 1., (0, 0, 49, 49), value=-1)
    q = (click[:, None] + .5) * .35 - .5
    q[:, :, 1] += 49.
    fine, tokens = net.encoder(image)
    local = sample(fine, q)
    coarse = sample(tokens.transpose(1, 2).reshape(-1, 192, 14, 14), q)
    loc = sample(net.coords.expand(len(click), -1, -1, -1), q)
    ref = net.initializer(torch.cat([local, coarse, loc], dim=-1))
    return tokens, ref


def mlp(n, hidden=64, out=192):
    return nn.Sequential(nn.Linear(n, hidden), nn.SiLU(), nn.Linear(hidden, out))


class MaskEncoder(nn.Module):
    """A soft body marker in its own view. Its center is an estimate, never a new measurement."""

    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(12), torch.arange(20), indexing="ij")
        self.register_buffer("grid", (torch.stack([x, y], -1) + .5) * torch.tensor([32., 30.]) - .5)
        self.net = nn.Sequential(nn.Conv2d(1, 4, 3, 2, 1), nn.SiLU(), nn.Flatten(),
                                 nn.Linear(4 * 6 * 10, 192))

    def forward(self, position):
        d = (position[:, None, None] - self.grid) / 24.
        mask = (-.5 * d.square().sum(-1)).exp()
        return self.net(mask[:, None])


class Body(nn.Module):
    """C reads the static desk once. A residual state then integrates learned latent writes."""

    def __init__(self, net, arm):
        super().__init__()
        if arm not in ARMS[1:]:
            raise ValueError(arm)
        self.arm = arm
        # Reuse only the scene read from C. The old head tracks the original texture.
        from copy import deepcopy
        self.memory = deepcopy(net.memory).requires_grad_(True)
        self.slots = nn.Parameter(net.slots.detach().clone())
        self.compress = nn.Sequential(nn.Linear(192, 12), nn.SiLU())
        self.layout = nn.Sequential(nn.Linear(196 * 12, 96), nn.LayerNorm(96), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(192 * 2 + 96 + 2, 192), nn.LayerNorm(192), nn.SiLU())
        self.geometry = nn.Linear(192, 6)
        nn.init.normal_(self.geometry.weight, std=.002)
        nn.init.zeros_(self.geometry.bias)
        self.register_buffer("center", torch.tensor([319.5, 179.5]))
        if arm != "F1":
            self.action = mlp(2)
            self.write = nn.Linear(192, 24)
            self.read = nn.Linear(192, 24)
            self.decode = nn.Linear(192, 2, bias=False)
            self.motion = mlp(192, 128, 2)
        if arm in ("F3", "F4"):
            self.body = mlp(4)
        if arm == "F4":
            self.mask = MaskEncoder()

    def begin(self, tokens, reference, click):
        state = torch.cat([reference, self.slots.expand(len(click), -1, -1)], 1)
        for block in self.memory:
            state = block(state, block.project(tokens[:, None])[0])
        off = click - self.center
        layout = self.layout(self.compress(tokens).flatten(1))
        c = self.context(torch.cat([state[:, 0], state[:, 1:].mean(1), layout, off / 180], 1))
        # Six learned local projective coefficients. Biases express only rough scale,
        # image axis conventions and perspective for an oblique view of the table.
        a, b, d, e, f, g = self.geometry(c).float().tanh().unbind(1)
        s = (1 + .45 * a) * (1 + .0022 * off[:, 1])
        m = torch.stack([torch.full_like(a, 4), 1.6 * b, .0035 * f, 1.6 * d, -3 + e,
                         .007 + .004 * g], 1).view(-1, 2, 3) * s[:, None, None]
        if self.arm == "F1":
            return m, off, c, None, None
        slots = state[:, 1:]
        w = self.write(slots).float().tanh().flatten(1)
        r = self.read(slots).float().tanh().flatten(1)
        return m, off, c, w, r

    @staticmethod
    def project(q, m, off):
        v = torch.bmm(q.float(), m.float())
        k = v[..., 2:]
        return (v[..., :2] - off[:, None] * k) / (1 + k).clamp_min(.25)

    def initial(self, click):
        z = click.new_zeros(len(click), 2 if self.arm == "F1" else 192)
        return z, torch.zeros_like(z), click, torch.zeros_like(click)

    def rollout(self, ctx, click, actions, carry=None, teacher=None, intervention=""):
        """Return contacts after each command, auxiliary motion and streaming carry."""
        m, off, c, w, r = ctx
        z, slots, prev, vel = self.initial(click) if carry is None else carry
        if self.arm == "F1":
            path = actions.cumsum(1) + z[:, None]
            pred = click[:, None] + self.project(path, m, off)
            return pred, None, (path[:, -1], slots, pred[:, -1], vel)
        # Center the write at a zero command so resting is an exact fixed point.
        code = self.action(actions).float() - self.action(torch.zeros_like(actions)).float()
        h0 = z + slots * r
        if self.arm == "F2" or intervention == "no_body":
            agents = code if intervention in ("no_agent", "no_history") else z[:, None] + code.cumsum(1)
            writes = code.roll(24, dims=-1) * w[:, None]
            memory = writes if intervention in ("no_slots", "no_history") else slots[:, None] + writes.cumsum(1)
            latent = agents + memory * r[:, None]
            pred = click[:, None] + self.project(self.decode(latent), m, off)
            z, slots = agents[:, -1], memory[:, -1]
        else:
            points, history = [], []
            for i, inc in enumerate(code.unbind(1)):
                pos, speed = prev.detach(), vel.detach()
                if intervention == "no_history":
                    pos, speed = click, torch.zeros_like(vel)
                marker = pos
                if teacher is not None:
                    xy, motion, mask = teacher
                    pos = torch.where(mask[:, i], xy[:, i], pos)
                    speed = torch.where(mask[:, i], motion[:, i], speed)
                feedback = self.body(torch.cat([(pos - self.center) / 180., speed / 4.], 1))
                if self.arm == "F4" and intervention != "no_mask":
                    feedback = feedback + self.mask(marker)
                update = inc * (1 + .25 * feedback.float().tanh())
                write = update.roll(24, dims=-1) * w
                z = update if intervention in ("no_agent", "no_history") else z + update
                slots = write if intervention in ("no_slots", "no_history") else slots + write
                h = z + slots * r
                step = self.project(self.decode(h)[:, None], m, off)[:, 0]
                point = click + step
                vel, prev = point - prev, point
                points.append(point)
                history.append(h)
            latent, pred = torch.stack(history, 1), torch.stack(points, 1)
        changes = torch.diff(latent, dim=1, prepend=h0[:, None])
        motion = self.motion(changes + .1 * c[:, None]).float()
        return pred, motion, (z, slots, pred[:, -1], vel)


def restore(net, out, arm):
    lock = json.loads((out / "locked.json").read_text())
    path = out / (arm + ".pt")
    if lock["C"] != C_HASH or digest(path) != lock[arm]["sha256"]:
        raise ValueError(f"Unexpected {arm} weights or source")
    model = Body(net, arm).to(net.slots.device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


class Player:
    """One user click and clean RGB at reset. No label input at any step."""

    def __init__(self, out: Path, arm: str):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if arm != "F0":
            self.net = source(self.device)
            self.model = restore(self.net, Path(out), arm)

    @torch.inference_mode()
    def reset(self, rgb, click):
        self.click = torch.as_tensor(click, device=self.device, dtype=torch.float32).reshape(1, 2).clone()
        if self.arm != "F0":
            features = encode(self.net, torch.as_tensor(resize(rgb)[None], device=self.device), self.click)
            self.ctx = self.model.begin(*features, self.click)
            self.carry = self.model.initial(self.click)

    @torch.inference_mode()
    def step(self, action):
        if self.arm == "F0":
            return self.click[0].cpu().numpy().copy()
        a = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(1, 1, 2)
        pred, _, self.carry = self.model.rollout(self.ctx, self.click, a, self.carry)
        return pred[0, 0].cpu().numpy().copy()
