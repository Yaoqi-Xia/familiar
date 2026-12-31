"""Frozen 007-C2 C interface and deterministic training-only crop generation."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from network import Tracker
from objective import Objective


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
REGULAR = ("translation", "pitch", "approach", "mixed")
SEED = 70071
STEPS, BATCH, LENGTH = 4000, 16, 4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline():
    old = ROOT / "c2_20261226"
    record = json.loads((old / "locked.json").read_text())["C"]
    path = old / "C" / "epoch_48.pt"
    if record["epoch"] != 48 or digest(path) != record["sha256"]:
        raise ValueError("Expected the locked C2 C model")
    return path


class Coarse:
    def __init__(self):
        self.net = Tracker().cuda().eval()
        self.net.load_state_dict(torch.load(baseline(), map_location="cpu", weights_only=True))
        self.obj = Objective(torch.ones(3)).cuda()
        self.net.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, small, clicks, carry=None):
        """B x T original reduced RGB. Only the initial click reaches the tracker."""
        rgb = torch.as_tensor(small, device="cuda").float().permute(0, 1, 4, 2, 3) / 127.5 - 1
        rgb = F.pad(rgb, (0, 0, 49, 49), value=-1)
        q = (torch.as_tensor(clicks, device="cuda").float() + .5) * .35 - .5
        q[..., 1] += 49
        output, state = self.net(rgb, q, carry)
        p, v = self.obj.decode(output)
        p[..., 1] -= 49
        return ((p + .5) / .35 - .5).cpu().numpy(), v.cpu().numpy(), state


def patch(gray, center, size):
    """Replicate borders. The geometric crop center is between the two middle samples."""
    x, y = center
    return cv2.getRectSubPix(gray, (size, size), (float(x), float(y)))


def observations(folder):
    rows = []
    for path in sorted(folder.glob("clip_*.npz")):
        with np.load(path) as clip:
            kind = str(clip["kind"])
            if kind in REGULAR:
                if clip["vis"].any():
                    raise ValueError(f"Unexpected hidden point in {path}")
                rows.append((str(path.relative_to(ROOT)), int(clip["seed"]), kind))
    return rows


def plan(n):
    """Each four-frame sample uses a single query and perturbation category."""
    rng = np.random.default_rng(SEED)
    count = STEPS * BATCH
    clips = np.concatenate([rng.permutation(n) for _ in range(count//n+1)])[:count]
    modes = rng.permutation(np.repeat(np.arange(5), np.array([60, 15, 15, 5, 5])*count//100))
    entries = np.column_stack((clips, rng.integers(0, 4, count),
                               rng.integers(1, 49-LENGTH, count), modes))
    # Radii for small perturbations, square rings for the largest/negative examples.
    angle = rng.uniform(0, 2*np.pi, (count, LENGTH, 1))
    unit = np.concatenate((np.cos(angle), np.sin(angle)), axis=-1)
    large = modes[:, None, None] >= 3
    unit /= np.where(large, abs(unit).max(axis=-1, keepdims=True), 1.)
    low, high = (np.asarray(v)[modes, None, None]
                 for v in ([0, 0, 5, 20, 49], [0, 5, 20, 48, 72]))
    delta = (unit * rng.uniform(low, high, size=(count, LENGTH, 1))).astype("f")
    return entries, delta


def cache(out):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cache"
    path.mkdir(exist_ok=True)
    if (path / "complete.json").exists():
        raise FileExistsError("Use the existing cache or choose a new run")
    started = time.perf_counter()
    train = observations(ROOT / "data_c/train") + observations(ROOT / "data_c2/train")
    val = observations(ROOT / "data_c/val")
    assert len({s for _, s, _ in train + val}) == len(train)+len(val)
    print("Training", len(train), Counter(row[2] for row in train), "Val", len(val), flush=True)
    entries, delta = plan(len(train))
    np.savez(path / "plan.npz", entries=entries, delta=delta)
    net = Coarse()
    for name, rows in (("train", train), ("val", val)):
        coarse, status = [], []
        for i in range(0, len(rows), 2):
            frames, clicks = [], []
            for file, *_ in rows[i:i+2]:
                with np.load(ROOT / file) as source:
                    frames.append(source["small"])
                    clicks.append(source["xy"][0])
            p, v, _ = net(np.stack(frames), np.stack(clicks))
            coarse.extend(p)
            status.extend(v)
            if i % 128 == 0:
                print("Coarse", name, i, round(time.perf_counter()-started, 1), flush=True)
        coords = np.stack(coarse)
        np.savez(path / f"{name}_C.npz", xy=coords, vis=np.stack(status))
        build(path, name, rows, coords, entries, delta, started)
    record = dict(train=train, val=val, baseline=digest(baseline()), plan=digest(path / "plan.npz"),
                  steps=STEPS, batch=BATCH, length=LENGTH, seed=SEED)
    (path / "complete.json").write_text(json.dumps(record, indent=2))
    print("Cache complete in seconds", time.perf_counter() - started)


def build(path, name, rows, coords, entries, delta, started):
    n = len(rows)
    size = len(entries)*LENGTH if name == "train" else n*4*47
    store = np.lib.format.open_memmap(path / f"{name}.npy", mode="w+", dtype="uint8",
                                       shape=(size, 160, 160))
    refs = np.empty((n, 4, 64, 64), np.uint8)
    offsets = np.empty((size, 2), np.float32)
    index = np.empty(size, np.int64)
    # Write by scene and store the inverse permutation to recover the sampled batches.
    order = np.argsort(entries[:, 0], kind="stable")
    lut = np.empty(len(entries), np.int64)
    lut[order] = np.arange(len(entries))
    if name == "train":
        np.save(path / "lookup.npy", lut)
    pos = 0
    for i, (file, *_rest) in enumerate(rows):
        with np.load(ROOT / file) as source:
            rgb, xy = source["rgb"], source["xy"]
        gray = cv2.cvtColor(rgb.reshape(-1, 640, 3), cv2.COLOR_RGB2GRAY).reshape(48, 360, 640)
        for j in range(4):
            refs[i, j] = patch(gray[0], xy[0, j], 64)
        if name == "train":
            ids = np.flatnonzero(entries[:, 0] == i)
            q, first, mode = entries[ids, 1:].T
            t = first[:, None] + np.arange(LENGTH)
            j = np.broadcast_to(q[:, None], t.shape)
            centers = np.where(mode[:, None, None] == 0, coords[i, t, j],
                               xy[t, j] + delta[ids])
            t, j, centers = t.ravel(), j.ravel(), centers.reshape(-1, 2)
        else:
            t, j = np.repeat(np.arange(1, 48), 4), np.tile(np.arange(4), 47)
            centers = coords[i, t, j]
        dest = slice(pos, pos+len(t))
        offsets[dest] = xy[t, j] - centers
        index[dest] = i*4 + j
        for frame, center in zip(t, centers):
            store[pos] = patch(gray[frame], center, 160)
            pos += 1
        if (i+1) % 128 == 0:
            print("Patches", name, i+1, pos, round(time.perf_counter()-started, 1), flush=True)
    assert pos == size and np.isfinite(offsets).all()
    store.flush()
    np.savez(path / f"{name}_labels.npz", refs=refs.reshape(-1, 64, 64),
             index=index, target=offsets)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    cache(parser.parse_args().out)
