"""Post-lock closed-loop evaluation. Distances refer to the original 640 x 360 pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .body_f import ARMS, DATA, OUT, restore, source
    from .train_f import COUNTS, load, predict
else:
    from body_f import ARMS, DATA, OUT, restore, source
    from train_f import COUNTS, load, predict


def norm(x):
    return np.linalg.norm(x, axis=-1)


def labels(data, split):
    rows = []
    for i in range(COUNTS[split]):
        with np.load(data / split / f"clip_{i:04d}.npz") as f:
            rows.append({k: f[k].item() for k in ("rig", "kind", "seed", "pair", "surface")})
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def pairs(pred, truth, meta):
    ids = np.unique(meta["pair"][meta["pair"] >= 0])
    groups = np.stack([np.flatnonzero(meta["pair"] == i) for i in ids])
    a, b = groups.T
    real = truth[a, -1] - truth[b, -1]
    estimate = pred[a, -1] - pred[b, -1]
    return dict(n=len(groups), correct=int(((real * estimate).sum(-1) > 0).sum()),
                true_separation=float(norm(real).mean()), separation=float(norm(estimate).mean()),
                vector_error=float(norm(real - estimate).mean()),
                end=float(norm(pred[groups, -1] - truth[groups, -1]).mean()))


def summarize(pred, truth, action, meta):
    dist = norm(pred[:, 1:] - truth[:, 1:])
    travel, actual = np.diff(pred, axis=1), np.diff(truth, axis=1)
    step = norm(travel - actual)
    moving = norm(actual) >= 1.
    stop = (action == 0).all(-1)
    cosine = (travel * actual).sum(-1) / np.maximum(1e-8, norm(travel) * norm(actual))
    loop = np.isin(meta["kind"], ["rectangle", "back_forth"])
    fixed = meta["rig"] == "fixed"
    result = dict(mean=float(dist.mean()), median=float(np.median(dist)),
                  p95=float(np.percentile(dist, 95)), step=float(step.mean()),
                  moving_step=float(step[moving].mean()), moving_n=int(moving.sum()),
                  angle45=float(np.mean(cosine[moving] >= 2**-.5)),
                  angle15=float(np.mean(cosine[moving] >= np.cos(np.pi / 12))),
                  stop_jitter=float(norm(travel[stop]).mean()), stop_n=int(stop.sum()),
                  within5=float(np.mean(dist < 5)), loop=float(dist[loop, -1].mean()),
                  end=float(dist[:, -1].mean()), pairs=pairs(pred, truth, meta),
                  fixed=float(dist[fixed].mean()), varied=float(dist[~fixed].mean()))
    for k in ("kind", "rig", "surface"):
        result[k] = {}
        for name in np.unique(meta[k]):
            ids = meta[k] == name
            e = dist[ids]
            result[k][str(name)] = dict(n=int(ids.sum()), mean=float(e.mean()),
                                        p95=float(np.percentile(e, 95)), end=float(e[:, -1].mean()))
    result["snapshots"] = {str(t): float(dist[:, t*15-1].mean()) for t in (1, 5, 10, 20, 30)
                           if t*15 <= dist.shape[1]}
    if dist.shape[1] >= 150:
        # Quantify stopped drift after actual movement, independent of any offset at stop.
        start = np.where(~stop, np.arange(stop.shape[1]) + 1, 0).max(axis=1)
        ids = np.flatnonzero((start > 0) & (start + 150 <= stop.shape[1]))
        drift = norm(pred[ids, start[ids]+150] - pred[ids, start[ids]])
        result.update(stop10=float(drift.mean()), stop10_max=float(drift.max()), stop10_n=len(ids),
                      stop10_position=float(dist[ids, start[ids]+149].mean()))
        continuous = meta["kind"] == "piecewise"
        result["continuous"] = {t: float(dist[continuous, int(t)*15-1].mean())
                                for t in result["snapshots"]}
    return result


def interventions(model, dataset, swap, truth, meta):
    token, ref, action, xy = dataset
    rng = np.random.default_rng(70107)
    order = np.stack([rng.permutation(action.shape[1]) for _ in range(len(action))])
    index = torch.as_tensor(order, device=action.device)[:, :, None].expand_as(action)
    shuffled = (token, ref, action.gather(1, index), xy)
    checks = {"swap_rgb": swap, "shuffle": shuffled}
    if model.arm != "F1":
        checks.update(no_agent=dataset, no_slots=dataset, no_history=dataset)
    if model.arm in ("F3", "F4"):
        checks["no_body"] = dataset
    if model.arm == "F4":
        checks["no_mask"] = dataset
    report, paired = {}, {}
    for check, sample in checks.items():
        pred = predict(model, sample, intervention=check).cpu().numpy()
        report[check] = float(norm(pred[:, 1:] - truth[:, 1:]).mean())
        paired[check] = pairs(pred, truth, meta)
    return report, paired


def contrast(all_pred, truth, meta):
    """Resample independent scenes, keeping both trajectories of every pair together."""
    _, cluster = np.unique(meta["seed"], return_inverse=True)
    n = int(cluster.max()) + 1
    ids = np.random.default_rng(70108).integers(0, n, size=(10000, n))
    size = np.bincount(cluster)[ids].sum(1)
    report = {}
    for first, second in (("F2", "F1"), ("F3", "F2"), ("F4", "F3"), ("F4", "F2")):
        diff = (norm(all_pred[first] - truth) - norm(all_pred[second] - truth))[:, 1:].mean(1)
        draws = np.bincount(cluster, weights=diff)[ids].sum(1) / size
        report[first + "-" + second] = dict(delta=float(diff.mean()),
                                           ci95=np.percentile(draws, [2.5, 97.5]).tolist())
    return report


def acceptance(short, long):
    return dict(mean=short["mean"] < 5, median=short["median"] < 3, p95=short["p95"] < 15,
                step=short["step"] < 1, direction=short["angle45"] > .95, loop=short["loop"] < 5,
                jitter=short["stop_jitter"] < .5, stop10=long["stop10"] < 3)


@torch.inference_mode()
def evaluate(data, out):
    torch.set_num_threads(1)
    lock = json.loads((out / "locked.json").read_text())
    net = source("cuda")
    models = {a: restore(net, out, a) for a in ARMS[1:]}
    report = dict(winner=lock["winner"], interventions={}, pairs_interventions={},
                  stream_difference={}, contrasts={}, prior={})
    seen = set()
    for split in ("train", "val", "test", "long"):
        meta = labels(data, split)
        seeds = set(meta["seed"])
        if seen & seeds:
            raise ValueError("Overlapping scene seeds")
        seen.update(seeds)
        if split not in ("test", "long"):
            continue
        report[split] = {}
        batch = load(net, data, split)
        if split == "test":
            swap = load(net, data, split, swap=True)
        truth, action = batch[-1].cpu().numpy(), batch[-2].cpu().numpy()
        all_pred = {}
        for arm in ARMS:
            model = models.get(arm)
            pred = predict(model, batch, chunk=1).cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError(arm)
            all_pred[arm] = pred
            summary = summarize(pred, truth, action, meta)
            report[split][arm] = summary
            print(split, arm, {k: round(v, 4) for k, v in summary.items() if isinstance(v, float)})
            if model is not None and split == "test":
                parallel = predict(model, batch).cpu().numpy()
                discrepancy = float(norm(pred - parallel).max())
                if discrepancy > .05:
                    raise ValueError(f"Check step vs clip predictions at {arm} ({discrepancy} px)")
                report["stream_difference"][arm] = discrepancy
                change, paired = interventions(model, batch, swap, truth, meta)
                report["interventions"][arm] = change
                report["pairs_interventions"][arm] = paired
        np.savez_compressed(out / (split + ".npz"), **all_pred)
        report["contrasts"][split] = contrast(all_pred, truth, meta)
        # Diagnostic for the perspective biases before learning any RGB correction.
        prior = restore(net, out, "F1")
        prior.geometry.weight.zero_()
        prior.geometry.bias.zero_()
        report["prior"][split] = summarize(predict(prior, batch).cpu().numpy(), truth, action, meta)
    report["passed"] = {a: acceptance(report["test"][a], report["long"][a]) for a in ARMS}
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Test contrasts", report["contrasts"]["test"])
    print("Interventions", report["interventions"])
    print("Passed", report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    evaluate(args.data, args.out)
