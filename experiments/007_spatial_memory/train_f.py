"""Matched action-conditioned rollouts, model selection on development scenes only."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .body_f import ARMS, C_HASH, DATA, OUT, Body, digest, encode, resize, source
else:
    from body_f import ARMS, C_HASH, DATA, OUT, Body, digest, encode, resize, source


SEED = 70081
SCHEDULE = ((1000, 16, .5), (2000, 48, .2), (4000, 96, 0.))
COUNTS = dict(train=2048, val=128, test=256, long=32)


def load(net, data, split, count=None, swap=False):
    """Keep only resized RGB, clicks, commands and loss targets in the training path."""
    n = count or COUNTS[split]
    frames, positions, actions = [], [], []
    device = net.slots.device
    for i in range(n):
        with np.load(data / split / f"clip_{i:04}.npz") as z:
            frames.append(resize(z["rgb"]))
            actions.append(z["actions"])
            positions.append(z["xy"])
    if swap:
        frames = frames[n // 2:] + frames[:n // 2]
    target = torch.as_tensor(np.stack(positions), device=device)
    action = torch.as_tensor(np.stack(actions), device=device)
    images = torch.as_tensor(np.stack(frames), device=device)
    features = [encode(net, images[i:i+32], target[i:i+32, 0]) for i in range(0, n, 32)]
    tokens, ref = (torch.cat(items, 0) for items in zip(*features))
    return tokens, ref, action, target


def objective(pred, motion, truth, action):
    delta = pred - truth[:, 1:]
    d = torch.diff(pred, dim=1, prepend=truth[:, :1])
    gt = truth.diff(dim=1)
    position = F.smooth_l1_loss(pred, truth[:, 1:])
    velocity = F.smooth_l1_loss(d, gt)
    if motion is not None:
        velocity = velocity + F.smooth_l1_loss(motion, gt)
    stopped = (action == 0).all(-1)
    stop = (d.abs().sum(-1) * stopped).sum() / stopped.sum().clamp_min(1)
    endpoint = F.smooth_l1_loss(pred[:, -1], truth[:, -1])
    loss = position + .5 * velocity + .2 * stop + .5 * endpoint
    return loss, delta.detach().norm(dim=-1).mean()


def inputs(batch, index, steps, prob, rng):
    tokens, ref, action, xy = batch
    teach = torch.as_tensor(rng.random((len(index), steps, 1)) < prob, device=xy.device)
    ids = torch.as_tensor(index, device=xy.device)
    return tokens[ids], ref[ids], action[ids, :steps], xy[ids, :steps+1], teach


class Graph:
    """Capture one training batch. Reset gradients before every replay."""

    def __init__(self, model, optimizer, batch, mixing):
        self.bufs = batch
        tokens, ref, action, xy, mask = batch
        self.optimizer = optimizer
        self.model = model
        self.params = list(model.parameters())

        def forward_backward():
            click = xy[:, 0]
            teacher = None
            if mixing and model.arm in ("F3", "F4"):
                teacher = (xy[:, :-1], xy[:, :-1].diff(dim=1, prepend=xy[:, :1]), mask)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctx = model.begin(tokens, ref, click)
            pred, motion, _ = model.rollout(ctx, click, action, teacher=teacher)
            loss, err = objective(pred, motion, xy, action)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.)
            return torch.stack([loss.detach(), err, norm])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                optimizer.zero_grad(set_to_none=False)
                forward_backward()
        torch.cuda.current_stream().wait_stream(stream)
        optimizer.zero_grad(set_to_none=False)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.stats = forward_backward()

    def update(self, batch, lr):
        for buf, item in zip(self.bufs, batch):
            buf.copy_(item)
        self.optimizer.zero_grad(set_to_none=False)
        self.graph.replay()
        for group, mult in zip(self.optimizer.param_groups, (.1, 1.)):
            group["lr"] = lr * mult
        self.optimizer.step()
        return self.stats


@torch.inference_mode()
def predict(model, dataset, intervention="", chunk=0):
    tokens, ref, action, xy = dataset
    click = xy[:, 0]
    if model is None:
        return click[:, None].expand_as(xy).clone()
    model.eval()
    ctx = model.begin(tokens, ref, click)
    state = None
    pieces = [click[:, None]]
    for a in action.split(chunk or action.size(1), 1):
        current, _, state = model.rollout(ctx, click, a, state, intervention=intervention)
        pieces.append(current)
    return torch.cat(pieces, 1)


def validate(model, val):
    err = (predict(model, val) - val[-1]).cpu().numpy()
    dist = np.linalg.norm(err[:, 1:], axis=-1)
    avg = float(dist.mean())
    p95 = float(np.percentile(dist, 95))
    step = float(np.linalg.norm(np.diff(err, axis=1), axis=-1).mean())
    return dict(mean=avg, p95=p95, step=step, score=avg + .2 * p95 + .5 * step)


def rate(i):
    factor = i / 200 if i <= 200 else .5 + .5 * math.cos(math.pi * (i - 200) / 3800)
    return 1e-5 + (3e-4 - 1e-5) * factor


def fit(net, train, val, arm, out):
    torch.manual_seed(SEED)
    model = Body(net, arm).cuda()
    old = [model.slots, *model.memory.parameters()]
    new = [p for p in model.parameters() if all(p is not q for q in old)]
    opt = torch.optim.AdamW([{"params": old}, {"params": new}], weight_decay=.001, fused=True)
    rng = np.random.default_rng(SEED)
    order = np.concatenate([rng.permutation(2048) for _ in range(16)])[:32000].reshape(-1, 8)
    total = sum(p.numel() for part in (net.encoder, net.initializer, model) for p in part.parameters())
    best, step, rows = None, 0, []
    start = perf_counter()
    print(f"{arm} params {total:,}", flush=True)
    for stop, steps, prob in SCHEDULE:
        model.train()
        graph = Graph(model, opt, inputs(train, order[step], steps, prob, rng), prob > 0)
        stats = torch.zeros(3, device="cuda")
        print(f"{arm} horizon {steps}, captured at {perf_counter()-start:.1f}s", flush=True)
        while step < stop:
            step += 1
            lr = rate(step)
            batch = inputs(train, order[step-1], steps, prob, rng)
            stats += graph.update(batch, lr)
            if step % 100:
                continue
            loss, err, norm = (stats / 100).tolist()
            stats.zero_()
            if not np.isfinite([loss, err, norm]).all():
                raise ValueError(f"Nonfinite update at {arm} {step}")
            row = dict(update=step, horizon=steps, lr=lr, train_loss=loss, train_mean=err,
                       grad_norm=norm, seconds=round(perf_counter()-start, 2))
            if step % 500 == 0:
                row["val"] = val_stats = validate(model, val)
                model.train()
                if best is None or val_stats["score"] < best["score"]:
                    torch.save(model.state_dict(), out / (arm + ".pt"))
                    best = dict(update=step, params=total, **val_stats)
            rows.append(row)
            (out / (arm + ".json")).write_text(json.dumps(rows, indent=2))
            print(arm, step, f"{row['seconds']:.1f}s", f"train {err:.3f}", row.get("val", ""), flush=True)
        del graph
    return dict(**best, sha256=digest(out / (arm + ".pt")), seconds=round(perf_counter()-start, 1))


def main(data, out):
    if (out / "locked.json").exists():
        raise FileExistsError("Use a new output directory for a new comparison")
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net = source("cuda")
    train, val = (load(net, data, name) for name in ("train", "val"))
    lock = {"C": C_HASH, "seed": SEED, "schedule": SCHEDULE, "F0": validate(None, val)}
    print("F0 val", lock["F0"], flush=True)
    for arm in ARMS[1:]:
        record = out / (arm + "_selected.json")
        if record.exists():
            best = json.loads(record.read_text())
            if best["sha256"] != digest(out / (arm + ".pt")):
                raise ValueError(arm)
        else:
            best = fit(net, train, val, arm, out)
            record.write_text(json.dumps(best, indent=2))
        lock[arm] = best
        print("selected", arm, best, flush=True)
    lock["winner"] = min(ARMS[1:], key=lambda arm: lock[arm]["score"])
    (out / "locked.json").write_text(json.dumps(lock, indent=2))
    print("Frozen for independent testing", lock["winner"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.data, args.out)
