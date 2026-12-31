"""Additional F5.5 control. Can self-predicted correspondence grids replace independent ones?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import body_f, cases_f5, geometry_f5, infer_f5
    from .score_f5 import difference, metrics, norm
else:
    import body_f, cases_f5, geometry_f5, infer_f5
    from score_f5 import difference, metrics, norm


def commands(offsets):
    """Independent point queries from a common start, with up to 10 mm per tick."""
    length = norm(offsets) * 100.
    unit = offsets / np.maximum(1e-9, norm(offsets)[:, None])
    step = np.clip(length[:, None] - np.arange(24), 0., 1.)
    return (unit[:, None] * step[:, :, None]).astype("f")


def references(data):
    anchors, targets = geometry_f5.geometry()
    clicks, seeds, labels = [], [], []
    for i in range(geometry_f5.N_SCENES):
        with np.load(data / f"scene_{i:04d}.npz") as f:
            seed = int(f["seed"])
            _, pixels, truth, _ = geometry_f5.sample_patch(f["H"], f["safe_mask"], seed, anchors, targets)
            # No calibration points besides the center click cross the simulator boundary.
            clicks.append(pixels[4])
            seeds.append(seed)
            labels.append(truth)
    return np.array(clicks), seeds, np.stack(labels)


def query(vision, model, clicks, offsets):
    cmd = commands(offsets)
    n = len(cmd)
    where = vision.device
    ids = torch.arange(len(clicks), device=where).repeat_interleave(n)
    xy = torch.as_tensor(clicks, device=where, dtype=torch.float32).repeat_interleave(n, 0)
    a = torch.as_tensor(cmd, device=where).repeat(len(clicks), 1, 1)
    endpoint = infer_f5.fixed(vision, model, ids, xy, a)[:, -1]
    return endpoint.cpu().numpy().astype(float).reshape(len(clicks), n, 2)


@torch.inference_mode()
def evaluate(data, out, source):
    lock = json.loads((out / "frozen.json").read_text())
    assert infer_f5.hashes(source) == lock["before"]
    torch.set_num_threads(1)
    net = body_f.source(lock["device"])
    clicks, seeds, labels = references(data)
    vision = infer_f5.Vision(net, data, seeds)
    anchors, targets = geometry_f5.geometry()
    weights = geometry_f5.local_weights(anchors, targets)
    offsets = np.vstack([anchors, targets])
    draws = np.random.default_rng(70506).integers(len(seeds), size=(10000, len(seeds)))
    stats, archive = {}, dict(truth=labels, click=clicks)
    for arm in infer_f5.ARMS:
        model = body_f.restore(net, source, arm).requires_grad_(False)
        endpoints = query(vision, model, clicks, offsets)
        predicted, direct = endpoints[:, :9], endpoints[:, 9:]
        interpolated = weights @ predicted
        mapped = geometry_f5.fit_projection(anchors, targets, predicted)
        archive[arm + "_references"] = predicted
        archive[arm] = np.stack([direct, interpolated, mapped])
        stats[arm] = {}
        baseline = norm(direct - labels)
        for name, xy in zip(("direct", "four", "nine"), (direct, interpolated, mapped)):
            errors = norm(xy - labels)
            stats[arm][name] = dict(**metrics(errors), change=difference(errors, baseline, draws),
                                    shift=float(norm(xy - direct).mean()))
        print(arm, [round(row["mean"], 4) for row in stats[arm].values()])
    assert infer_f5.hashes(source) == lock["after"]
    np.savez_compressed(out / "probe.npz", **archive)
    (out / "probe.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=cases_f5.DATA)
    p.add_argument("--source", type=Path, default=body_f.OUT)
    p.add_argument("--out", type=Path, default=cases_f5.OUT)
    args = p.parse_args()
    evaluate(args.data, args.out, args.source)
