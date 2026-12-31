"""Matched G2/G3/G4 training. Only the train and validation caches are accessible here."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter
import time

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import body_f, cache_g, joint_g
    from .vision_g import OUT, SIZES, PROTOCOL, prepare, sources
else:
    import body_f, cache_g, joint_g
    from vision_g import OUT, SIZES, PROTOCOL, prepare, sources


SEED = 70707
SELECT = "D mean + 0.2 D P95 + 0.5 D step. Earliest minimum after update 2000."


def dataset(out, split, count=None):
    if split not in ("train", "val"):
        raise ValueError(split)
    keys = ["F1", "F2", "slots", "actions", "xy"]
    result = {key: [] for key in keys}
    for i in range(count or SIZES[split]):
        with np.load(cache_g.row(cache_g.folder(out, split), i)) as f:
            if (int(f["seed"]) != (880000 if split == "train" else 881000) + i
                    or f["protocol"] != PROTOCOL):
                raise ValueError((split, i))
            for k in keys:
                result[k].append(f[k])
    return {k: torch.from_numpy(np.stack(v)).cuda() for k, v in result.items()}


def paired(batch, key, ids, steps):
    # C and D share identical commands. A and B supervise their zero-command anchors.
    current = batch[key][ids, :steps+1]
    scene = torch.cat([current[:, :1].expand_as(current), current], 0)
    actions = batch["actions"][ids, :steps].repeat(2, 1, 1)
    slots = batch["slots"][ids].repeat(2, 1, 1)
    target = batch["xy"][ids, :, 1:steps+1]
    world = torch.cat([target[:, 2], target[:, 3]], 0)
    anchor = torch.cat([target[:, 0], target[:, 1]], 0)
    return scene, slots, actions, world, anchor


def loss_terms(model, args):
    scene, slots, actions, truth, anchor = args
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, conf, hidden = model(scene, slots, actions)
        still_logit = model.quality(torch.cat([hidden, torch.zeros_like(hidden[..., :4])], -1)).squeeze(-1)
    # Full precision for coordinates. Every displacement includes the known click at time zero.
    actual = scene[:, 1:, :2]
    err = pred - truth
    labels = torch.cat([err.detach().norm(dim=-1), (actual-anchor).norm(dim=-1)]) < 5.
    quality = F.binary_cross_entropy_with_logits(torch.cat([conf, still_logit]).float(), labels.float())
    zero = torch.zeros_like(err[:, :1])
    velocity = err.diff(dim=1, prepend=zero)
    position = F.smooth_l1_loss(pred, truth)
    step = F.smooth_l1_loss(velocity, torch.zeros_like(velocity))
    offset = F.smooth_l1_loss(pred-actual, truth-anchor)
    end = F.smooth_l1_loss(pred[:, -1], truth[:, -1])
    loss = position + .5*step + .5*offset + .3*end + .1*quality
    return loss, torch.stack([loss.detach(), err.detach().chunk(2)[1].norm(dim=-1).mean(),
                              (pred.detach()-actual-truth+anchor).norm(dim=-1).mean()])


@torch.inference_mode()
def validate(model, batch, key):
    model.eval()
    idx = torch.arange(len(batch["xy"]), device="cuda")
    scene, slots, a, gt, anchor = paired(batch, key, idx, 96)
    pred, _, _ = model(scene, slots, a)
    error = (pred - gt).cpu().numpy()
    c, d = np.split(error, 2)
    dist = np.linalg.norm(d, axis=-1)
    mean = float(dist.mean())
    p95 = float(np.percentile(dist, 95))
    step = float(np.linalg.norm(np.diff(d, axis=1, prepend=np.zeros_like(d[:, :1])), axis=-1).mean())
    body = float((pred-scene[:, 1:, :2]-gt+anchor).norm(dim=-1).mean())
    return dict(mean=mean, p95=p95, step=step, body=body, fixed=float(np.linalg.norm(c,axis=-1).mean()),
                score=mean+.2*p95+.5*step)


def order():
    rng = np.random.default_rng(SEED)
    return torch.as_tensor(np.concatenate([rng.permutation(512) for _ in range(63)])[:32000]
                           .reshape(4000, 8), device="cuda")


def rate(step):
    frac = step/200 if step <= 200 else .5 + .5*math.cos(math.pi*(step-200)/3800)
    return 1e-5 + .00029*frac


def create(arm, f2):
    torch.manual_seed(SEED)
    model = joint_g.Joint(arm, f2).cuda()
    inherited = model.inherited()
    new = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([dict(params=new), dict(params=inherited)], weight_decay=.001, fused=True)
    return model, opt


def update(model, opt, args, lr):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss, stats = loss_terms(model, args)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.param_groups[0]["lr"] = lr
    opt.param_groups[1]["lr"] = .1 * lr
    opt.step()
    return stats


def smoke(f2, out):
    training = dataset(out, "train", 16)
    report = {}
    for arm in ("G0", "G1", "G2", "G3"):
        model = joint_g.Joint(arm, f2).cuda()
        report[arm] = validate(model, training, "F1" if arm == "G2" else "F2")
    model, opt = create("G3", f2)
    for i in range(256):
        ids = torch.arange(8, device="cuda") + (i % 2)*8
        update(model, opt, paired(training, "F2", ids, 96), .0003)
    report["G3_fit"] = validate(model, training, "F2")
    print("16-group smoke", report, flush=True)
    if report["G3_fit"]["body"] >= report["G3"]["body"]:
        raise RuntimeError("Smoke test failed to improve the relative projection")
    (out / "smoke.json").write_text(json.dumps(report, indent=2))


def fit(arm, train, val, order, f2, out, fork=None):
    key = "F1" if arm == "G2" else "F2"
    model, opt = create(arm, f2)
    rows, first = [], 1
    if arm == "G4":
        weights, state, rows = fork
        model.load_state_dict(weights)
        opt.load_state_dict(state)
        for p in model.inherited():
            p.requires_grad_(True)
        first = 2001
    start = perf_counter()
    stats = torch.zeros(3, device="cuda")
    best = None
    for i in range(first, 4001):
        length = 16 if i <= 1000 else 48 if i <= 2000 else 96
        stats += update(model, opt, paired(train, key, order[i-1], length), rate(i))
        if i % 100:
            continue
        loss, mean, relative = (stats/100).tolist()
        if not np.isfinite([loss, mean, relative]).all():
            raise RuntimeError(f"Nonfinite {arm} training at step {i}")
        stats.zero_()
        row = dict(update=i, horizon=length, lr=rate(i), loss=loss, train_mean=mean,
                   train_body=relative)
        if i % 500 == 0:
            report = validate(model, val, key)
            row["val"] = report
            if i > 2000 and (best is None or report["score"] < best["score"]):
                torch.save(model.state_dict(), out / (arm+".pt"))
                best = dict(update=i, **report)
            print(arm, i, f"{perf_counter()-start:.1f}s", "train", round(mean,3),
                  "val", {k: round(v,3) for k,v in report.items()}, flush=True)
        rows.append(row)
        if arm == "G3" and i == 2000:
            fork = deepcopy((model.state_dict(), opt.state_dict(), rows))
        (out / (arm+".json")).write_text(json.dumps(rows, indent=2))
    best.update(sha256=body_f.digest(out/(arm+".pt")), optimized=sum(p.numel() for p in model.parameters()
                                                                   if p.requires_grad))
    return best, fork


def main(out, pilot, wait):
    if (out/"locked.json").exists():
        raise FileExistsError("Choose a fresh G directory to retrain")
    prepare()
    record = sources()
    if json.loads((out/"inputs.json").read_text()) != dict(sources=record, protocol=PROTOCOL):
        raise RuntimeError("Frozen cache mismatch")
    f2 = body_f.restore(body_f.source("cpu"), body_f.OUT, "F2").requires_grad_(False)
    if pilot:
        smoke(f2, out)
        return
    if not (out/"smoke.json").exists():
        smoke(f2, out)
    start = perf_counter()
    while any(len(list(cache_g.folder(out, s).glob("group_*.npz"))) != SIZES[s] for s in ("train", "val")):
        if perf_counter()-start > wait:
            raise TimeoutError("Waiting for the train/val cache")
        time.sleep(3)
    train, val = dataset(out, "train"), dataset(out, "val")
    seq = order()
    lock = dict(protocol=PROTOCOL, sources=record, seed=SEED, selection=SELECT)
    for arm in ("G0", "G1"):
        lock[arm] = validate(joint_g.Joint(arm, f2).cuda(), val, "F2")
    fork = None
    for arm in ("G2", "G3", "G4"):
        lock[arm], fork = fit(arm, train, val, seq, f2, out, fork)
    lock["winner"] = min(("G2","G3","G4"), key=lambda a: lock[a]["score"])
    if sources() != record:
        raise RuntimeError("Source changed")
    (out/"locked.json").write_text(json.dumps(lock,indent=2))
    print("Locked for independent evaluation", lock["winner"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--wait", type=int, default=900)
    options = parser.parse_args()
    main(options.out, options.pilot, options.wait)
