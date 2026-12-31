"""007-G dynamic projection and single-observation interface. No simulator imports."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from . import body_f
    from .vision_g import ARMS, OUT, Vision, prepare, sources, PROTOCOL
else:
    import body_f
    from vision_g import ARMS, OUT, Vision, prepare, sources, PROTOCOL


def transport(q, m, off):
    """Project local coordinates under a per-frame two-by-three map."""
    v = (q[..., :1]*m[..., :3] + q[..., 1:]*m[..., 3:])
    return (v[..., :2] - off*v[..., 2:]) / (1 + v[..., 2:]).clamp_min(.25)


class Joint(nn.Module):
    """Static visual reference, causal motion memory and a current-view residual head."""

    def __init__(self, arm, f2):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer("center", torch.tensor([319.5, 179.5]))
        self.register_buffer("scale", torch.tensor([1., 1., .003, 1., 1., .003]))
        self.register_buffer("nominal", torch.tensor([4., 0., 0., 0., -3., .007]))
        if arm in ("G1", "G3", "G4"):
            for name in ("action", "write", "read", "decode"):
                setattr(self, name, deepcopy(getattr(f2, name)).cpu().requires_grad_(False))
        if arm in ("G2", "G3", "G4"):
            self.scene = nn.Sequential(nn.Linear(192, 64), nn.LayerNorm(64), nn.SiLU())
            self.fuse = nn.Sequential(nn.Linear(64*3+18, 192), nn.LayerNorm(192), nn.SiLU(),
                                      nn.Linear(192, 96), nn.SiLU())
            self.delta = nn.Linear(96, 6)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
            self.adapt = nn.Sequential(nn.Linear(2, 24, bias=False), nn.Tanh(),
                                       nn.Linear(24, 2, bias=False))
            nn.init.zeros_(self.adapt[-1].weight)
            self.quality = nn.Sequential(nn.Linear(100, 48), nn.SiLU(), nn.Linear(48, 1))

    def inherited(self):
        if self.arm not in ("G3", "G4"):
            return []
        return [p for m in (self.write, self.read, self.decode) for p in m.parameters()]

    def integrate(self, actions, slots, previous=None):
        if self.arm == "G2":
            path = actions.cumsum(1)
            if previous is not None:
                path = path + previous[:, None]
            return path, path[:, -1]
        code = self.action(actions) - self.action(torch.zeros_like(actions))
        w = self.write(slots).tanh().flatten(1)
        r = self.read(slots).tanh().flatten(1)
        agents = code.cumsum(1)
        memory = (code.roll(24, -1)*w[:, None]).cumsum(1)
        if previous is not None:
            agents = agents + previous[0][:, None]
            memory = memory + previous[1][:, None]
        return self.decode(agents + memory*r[:, None]), (agents[:, -1], memory[:, -1])

    def project(self, origin, current, mean, q):
        """The original F projection is the zero residual. No motion gives the E3 point."""
        p, p0 = current[..., :2], origin[..., :2]
        m, m0 = current[..., 4:10], origin[..., 4:10]
        base = self.scene(origin[..., 10:]).expand(-1, len(current[0]), -1)
        x = torch.cat([base, self.scene(current[..., 10:]), self.scene(mean),
                       (p-self.center)/180, (p-p0)/120, current[..., 2:4],
                       (m-self.nominal)/self.scale, (m-m0)/self.scale], -1)
        context = self.fuse(x)
        matrix = m + self.delta(context).float().tanh()*self.scale
        local = q + self.adapt(q/32).float()*2.
        body = transport(local, matrix, p-self.center)
        z = torch.cat([context, q.detach()/30., body.detach()/120.], -1)
        conf = self.quality(z).squeeze(-1)
        return p + body, conf, context

    def forward(self, features, slots, actions, intervention="", oracle_anchor=None):
        """Return the path after each command. Prefixed sums never read a future frame."""
        origin = features[:, :1]
        current = features[:, 1:]
        p = current[..., :2]
        if self.arm == "G0":
            return p, None, None
        q, _ = self.integrate(actions, slots)
        if self.arm == "G1":
            return p + transport(q, origin[..., 4:10], origin[..., :2]-self.center), None, None
        if intervention == "first_view":
            still = origin.expand_as(current)
            coords, _, _ = self.project(origin, still, still[..., 10:], q)
            return p + (coords-origin[..., :2]), None, None
        mean = features[..., 10:].cumsum(1)[:, 1:]
        mean = mean / torch.arange(2, features.size(1)+1, device=features.device)[None, :, None]
        if intervention == "no_history":
            mean = current[..., 10:]
        if intervention == "no_motion_memory":
            q = self.integrate(actions, slots)[0].diff(dim=1, prepend=torch.zeros_like(q[:, :1]))
        coords, conf, hidden = self.project(origin, current, mean, q)
        if oracle_anchor is not None:
            # Only substitute the additive anchor, holding the observed local features fixed.
            coords = (coords - p) + oracle_anchor
        return coords, conf, hidden


def restore(arm, f2, out, device):
    model = Joint(arm, f2)
    if arm in ARMS[2:]:
        lock = json.loads((out/"locked.json").read_text())
        path = out / (arm+".pt")
        if (lock["protocol"] != PROTOCOL or lock["sources"] != sources()
                or body_f.digest(path) != lock[arm]["sha256"]):
            raise ValueError(f"Unexpected {arm} checkpoint")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.to(device).eval().requires_grad_(False)


class Player:
    """Frozen streaming inference for a single RGB camera. Anchor quality is a proxy for G0/G1."""

    def __init__(self, out: Path = OUT, arm="G3"):
        prepare()
        self.key = "F1" if arm == "G2" else "F2"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vision = Vision(self.device, (self.key,))
        self.model = restore(arm, self.vision.bodies.get("F2"), Path(out), self.device)
        self.arm = arm

    @torch.inference_mode()
    def reset(self, rgb, click):
        init = np.asarray(click, dtype=np.float32).reshape(1, 2)
        carry = self.vision.initialize(rgb[None], init, False)
        result, self.carry = self.vision.observe(rgb[None, None], carry)
        self.origin = self.latest = result[self.key]
        self.last_image = rgb.copy()
        self.slots = result.get("slots")
        self.context_sum = self.origin[..., 10:].clone()
        self.count = 1
        self.motion = None

    @torch.inference_mode()
    def step(self, rgb, action):
        if not np.array_equal(rgb, self.last_image):
            result, self.carry = self.vision.observe(rgb[None, None], self.carry)
            self.latest = result[self.key]
            self.last_image = rgb.copy()
        now = self.latest
        self.count += 1
        self.context_sum += now[..., 10:]
        anchor, pred = now[..., :2], now[..., :2]
        confidence = now[..., 2]
        if self.arm != "G0":
            commands = torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(1, 1, 2)
            q, self.motion = self.model.integrate(commands, self.slots, self.motion)
            if self.arm == "G1":
                pred = anchor + transport(q, self.origin[..., 4:10], self.origin[..., :2]-self.model.center)
            else:
                pred, logit, _ = self.model.project(self.origin, now, self.context_sum/self.count, q)
                confidence = logit.sigmoid()
        output = torch.cat([pred, anchor, confidence[..., None]], -1).reshape(5).cpu().numpy()
        return output[:2].copy(), output[2:4].copy(), float(output[4])
