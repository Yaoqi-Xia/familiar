"""Matched 007-E neural arms. E4 alone learns from inter-frame displacement errors."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from inputs_e import ROOT, STEPS, SEED, LENGTH, BATCH, baseline, digest
from refiner_e import Refiner, correction, losses


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")


def check_cache(out):
    src = out / "cache"
    manifest = json.loads((src / "complete.json").read_text())
    if manifest["baseline"] != digest(baseline()) or manifest["plan"] != digest(src / "plan.npz"):
        raise ValueError("Frozen inputs have changed")
    return manifest


def prepare_controls(out):
    """Run all three non-training controls on the same existing validation clips."""
    from classic_e import E1, E2
    cv2.setNumThreads(3)
    val = check_cache(out)["val"]
    with np.load(out / "cache/val_C.npz") as frozen:
        xy, vis = frozen["xy"], frozen["vis"]
    preds = {"E0": (xy.copy(), vis.copy()),
             "E1": (np.full_like(xy, np.nan), np.ones_like(vis)),
             "E2": (xy.copy(), vis.copy())}
    truth = []
    for i, (file, *_) in enumerate(val):
        with np.load(ROOT / file) as clip:
            truth.append(clip["xy"])
            rgb = clip["rgb"]
        for name, cls in (("E1", E1), ("E2", E2)):
            tracker = cls(rgb[0], truth[-1][0])
            p, v = preds[name]
            for t in range(1, len(rgb)):
                p[i,t], v[i,t] = tracker.step(rgb[t], xy[i,t], vis[i,t])
    scores = {}
    for name, (p, v) in preds.items():
        mask = v[:,1:] == 0
        error = np.linalg.norm(p[:,1:]-np.stack(truth)[:,1:], axis=-1)
        scores[name] = dict(coverage=float(mask.mean()), mean_returned_px=float(np.nanmean(error)),
                            p95_returned_px=float(np.nanpercentile(error, 95)),
                            accurate_display_5px=((error<=5) & mask).mean())
        print(name, scores[name], flush=True)
    write(out / "controls_val.json", scores)


class Samples:
    def __init__(self, path, split):
        self.frames = np.load(path / f"{split}.npy", mmap_mode="r")
        with np.load(path / f"{split}_labels.npz") as data:
            self.refs, self.index, self.target = data["refs"], data["index"], data["target"]
        if split == "train":
            lut = np.load(path / "lookup.npy")
            assert np.array_equal(np.sort(lut), np.arange(STEPS*BATCH))
            self.batches = lut.reshape(STEPS, BATCH)

    def batch(self, i):
        where = (self.batches[i, :, None] * LENGTH + np.arange(LENGTH)).ravel()
        return tuple(torch.from_numpy(a).cuda(non_blocking=True)
                     for a in (self.refs[self.index[where]], self.frames[where], self.target[where]))


@torch.inference_mode()
def validate(data, net):
    net.eval()
    steps = []
    for start in range(0, len(data.index), 64):
        sl = slice(start, start+64)
        ref = torch.from_numpy(data.refs[data.index[sl]]).cuda()
        image = torch.from_numpy(data.frames[sl].copy()).cuda()
        steps.append(correction(net(ref, image)).cpu().numpy())
    residual = np.concatenate(steps) - data.target
    mag = np.linalg.norm(residual, axis=-1)
    step = np.linalg.norm(np.diff(residual.reshape(-1, 47, 4, 2), axis=1), axis=-1).mean()
    mean, p95 = mag.mean(), np.percentile(mag, 95)
    return dict(mean=float(mean), p95=float(p95), step=float(step),
                score=float(mean+.2*p95+.5*step))


def lr(i):
    warmup = STEPS // 20
    factor = i / warmup if i <= warmup else .5+.5*math.cos(math.pi*(i-warmup)/(STEPS-warmup))
    return 1e-5 + (3e-4-1e-5) * factor


def train(out, arm, resume):
    manifest = check_cache(out)
    path = out / arm
    path.mkdir(exist_ok=True)
    weight = {"E3": 0., "E4": .5}[arm]
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    net = Refiner().cuda().to(memory_format=torch.channels_last)
    initial = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes()
                                     for t in net.parameters())).hexdigest()
    protocol = dict(arm=arm, motion_weight=weight, initial=initial, baseline=manifest["baseline"],
                    plan=manifest["plan"], cache=digest(out / "cache/complete.json"),
                    parameters=sum(p.numel() for p in net.parameters()), steps=STEPS,
                    lr_max=.0003, lr_floor=.00001, warmup=STEPS//20,
                    batch=BATCH, frames=LENGTH, precision="BF16 train, FP32 validation",
                    seed=SEED, optimizer="AdamW", weight_decay=.001,
                    train_code=digest(Path(__file__)), refiner_code=digest(Path(__file__).with_name("refiner_e.py")),
                    select="min mean + .2 P95 + .5 step error on validation, earlier tie")
    print("Protocol", protocol, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=.0003, weight_decay=.001, fused=True)
    history = []
    start = perf_counter()
    if (path / "protocol.json").exists():
        if not resume or json.loads((path / "protocol.json").read_text()) != protocol:
            raise ValueError(f"Cannot reuse {path} with different inputs or without --resume")
        if (path / "latest.pt").exists():
            prev = torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
            net.load_state_dict(prev["model"])
            opt.load_state_dict(prev["optimizer"])
            history = prev["history"]
            start -= history[-1]["seconds"]
    write(path / "protocol.json", protocol)
    first = history[-1]["updates"] if history else 0
    train_data, val = (Samples(out / "cache", name) for name in ("train", "val"))
    total = torch.zeros(5, device="cuda")
    for i in range(first+1, STEPS+1):
        net.train()
        ref, image, target = train_data.batch(i-1)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate = lr(i)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(ref, image)
        loss, parts = losses(pred, target, net.grid, weight, LENGTH)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        total += parts
        if i in (1, 20) or i % 100 == 0:
            print(arm, i, np.round((total / ((i-1) % 500+1)).tolist(), 4),
                  "secs", round(perf_counter()-start, 1), flush=True)
        if i % 500 == 0:
            terms = (total/500).tolist()
            if not np.isfinite(terms).all():
                raise ValueError(f"Non-finite training statistics at {i}")
            total.zero_()
            report = dict(updates=i, lr=rate, **dict(zip(["loss","position","match","motion","conf"], terms)),
                          **validate(val, net), seconds=perf_counter()-start)
            print("Validation", arm, report, flush=True)
            history.append(report)
            torch.save(net.state_dict(), path / f"step_{i}.pt")
            torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), history=history),
                       path / "latest.tmp")
            (path / "latest.tmp").replace(path / "latest.pt")
            with (path / "history.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, history[0].keys())
                w.writeheader()
                w.writerows(history)
    best = min(history, key=lambda r: r["score"])
    write(path / "selection.json", dict(selected=best, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
          sha256=digest(path / f"step_{best['updates']}.pt"), elapsed=history[-1]["seconds"]))
    print("Selected", arm, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=("controls","E3","E4"), default=["controls","E3","E4"])
    args = parser.parse_args()
    for name in args.arms:
        if name == "controls":
            prepare_controls(args.out)
        else:
            train(args.out, name, args.resume)
