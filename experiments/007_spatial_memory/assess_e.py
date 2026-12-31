"""Lock both 007-E trials, stream independent clips and retain every arm's predictions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from classic_e import E1, E2
from inputs_e import Coarse, ROOT, REGULAR, STEPS, baseline, digest, patch
from refiner_e import Refiner, correction
from train_e import check_cache

DATA = ROOT / "data_e"
SPLITS = {"test": (850000, 128, 48), "static": (851000, 8, 192), "long": (852000, 8, 192)}
ARMS = ("E0", "E1", "E2", "E3", "E4")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lock(out):
    data = check_cache(out)
    sets = {seed for name in ("train", "val") for _, seed, _ in data[name]}
    for start, size, _ in SPLITS.values():
        if sets.intersection(range(start, start+size)):
            raise ValueError("Duplicate evaluation seeds")
        sets.update(range(start, start+size))
    spec = dict(E0=digest(baseline()), splits=SPLITS, cudnn_tf32=False,
                code={file: digest(Path(__file__).with_name(file + ".py"))
                      for file in ("classic_e", "inputs_e", "refiner_e", "train_e", "assess_e")})
    for arm in ("E3", "E4"):
        base = out / arm
        run = read(base / "protocol.json")
        if run.pop("arm") != arm or run.pop("motion_weight") != (0. if arm == "E3" else .5):
            raise ValueError("Unexpected ablation")
        if (run != spec.setdefault("protocol", run) or run["cache"] != digest(out / "cache/complete.json")
                or run["train_code"] != spec["code"]["train_e"]
                or run["refiner_code"] != spec["code"]["refiner_e"]):
            raise ValueError("Ablation runs do not match")
        history = list(csv.DictReader((base / "history.csv").open(encoding="utf8")))
        if [int(r["updates"]) for r in history] != list(range(500, STEPS+1, 500)):
            raise ValueError(f"Incomplete {arm}")
        step = int(min(history, key=lambda r: float(r["score"]))["updates"])
        selected = read(base / "selection.json")
        checkpoint = base / f"step_{step}.pt"
        if selected["selected"]["updates"] != step or selected["sha256"] != digest(checkpoint):
            raise ValueError(f"Selection mismatch for {arm}")
        spec[arm] = dict(step=step, sha256=selected["sha256"])
    target = out / "lock.json"
    serial = json.dumps(spec, indent=2)
    if target.exists() and target.read_text() != serial:
        raise ValueError("Cannot mix runs under the same lock")
    if not target.exists():
        target.write_text(serial)
    print("Locked", spec["E3"], spec["E4"], flush=True)
    return spec


def load_models(out, spec):
    nets = {}
    for arm in ("E3", "E4"):
        net = Refiner().cuda().eval().to(memory_format=torch.channels_last)
        weights = out / arm / f"step_{spec[arm]['step']}.pt"
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        nets[arm] = net
    return nets


def inputs(rgb, xy, side):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    crops = np.stack([patch(gray, point, side) for point in xy])
    return torch.from_numpy(crops).cuda()


class Learned:
    def __init__(self, net, rgb0, clicks):
        self.net = net
        self.template = net.template(inputs(rgb0, clicks, 64))

    def step(self, rgb, coarse):
        # If C points completely away from the image there is no template evidence.
        inside = ((coarse >= 0) & (coarse <= [639, 359])).all(axis=-1)
        image = inputs(rgb, coarse.clip([0, 0], [639, 359]), 160)
        values = self.net.locate(self.template, image)
        response = torch.cat([correction(values), values[-1].sigmoid()[:, None]], 1).cpu().numpy()
        response[~inside] = 0
        return coarse + response[:, :2], response[:, 2]


def coarse_step(net, rgb, clicks, carry):
    small = cv2.resize(rgb, (224, 126), interpolation=cv2.INTER_AREA)
    p, v, carry = net(small[None, None], clicks[None], carry)
    return p[0, 0], v[0, 0], carry


@torch.inference_mode()
def replay(rgb, clicks, net, nets):
    """Every arm receives exactly the same initial reference. No further labels."""
    result = {}
    for a in ARMS:
        result[a+"_xy"] = np.empty((len(rgb), *clicks.shape), np.float32)
        result[a+"_xy"][0] = clicks
        result[a+"_vis"] = np.zeros((len(rgb), len(clicks)), np.uint8)
    for a in nets:
        result[a+"_conf"] = np.ones((len(rgb), len(clicks)), np.float32)
    _, _, carry = coarse_step(net, rgb[0], clicks, None)
    pin, template = E1(rgb[0], clicks), E2(rgb[0], clicks)
    result["initialized"] = pin.initialized
    result["E1_vis"][0, ~pin.initialized] = 1
    result["E1_xy"][0, ~pin.initialized] = np.nan
    refs = {a: Learned(n, rgb[0], clicks) for a, n in nets.items()}
    ms = np.empty((len(rgb)-1, 5), float)
    for t in range(1, len(rgb)):
        frame = rgb[t]
        stamp = perf_counter()
        p, v, carry = coarse_step(net, frame, clicks, carry)
        ms[t-1, 0] = perf_counter() - stamp
        result["E0_xy"][t], result["E0_vis"][t] = p, v
        for i, (a, ctrl) in enumerate((("E1", pin), ("E2", template)), 1):
            stamp = perf_counter()
            pt, vt = ctrl.step(frame, p, v)
            ms[t-1, i] = perf_counter() - stamp
            result[a+"_xy"][t], result[a+"_vis"][t] = pt, vt
        for i, (a, ref) in enumerate(refs.items(), 3):
            stamp = perf_counter()
            pt, confidence = ref.step(frame, p)
            ms[t-1, i] = perf_counter() - stamp
            result[a+"_xy"][t], result[a+"_vis"][t], result[a+"_conf"][t] = pt, v, confidence
    ms[:, 2:] += ms[:, :1]
    result["ms"] = ms * 1000
    return result


def assess(out):
    cv2.setNumThreads(3)
    torch.set_num_threads(2)
    # Near ties in C's heatmap can switch peak indices under TF32 rounding.
    torch.backends.cudnn.allow_tf32 = False
    spec = lock(out)
    net, nets = Coarse(), load_models(out, spec)
    with np.load(ROOT / "data_c/val/clip_0000.npz") as sample:
        replay(sample["rgb"][:8], sample["xy"][0], net, nets)
    start = perf_counter()
    for split, (seed, size, length) in SPLITS.items():
        folder = out / split
        folder.mkdir(exist_ok=True)
        pairs = Counter()
        for i in range(size):
            dest = folder / f"clip_{i:04d}.npz"
            if not dest.exists():
                with np.load(DATA / split / dest.name) as d:
                    if int(d["seed"]) != seed+i or d["vis"].any() or int(d["fps"]) != 15:
                        raise ValueError(f"Unexpected data {split}/{i}")
                    rgb, xy = d["rgb"], d["xy"]
                    assert rgb.shape == (length, 360, 640, 3) and xy.shape == (length, 4, 2)
                    pred = replay(rgb, xy[0].copy(), net, nets)
                    tmp = dest.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez(f, **pred, truth=xy, kind=d["kind"], surface=d["surface"],
                                 seed=d["seed"], lock=digest(out/"lock.json"))
                    tmp.replace(dest)
            with np.load(dest) as r:
                if str(r["lock"]) != digest(out / "lock.json") or int(r["seed"]) != seed+i:
                    raise ValueError(f"Stale output {dest}")
                pairs[str(r["kind"]), str(r["surface"])] += 1
            if i == 0 or (i+1) % 8 == 0:
                print(split, i+1, "of", size, "elapsed", round(perf_counter()-start, 2), flush=True)
        if split == "test":
            assert set(k for k, _ in pairs) == set(REGULAR) and len(pairs) == 32 and set(pairs.values()) == {4}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    assess(parser.parse_args().out)
