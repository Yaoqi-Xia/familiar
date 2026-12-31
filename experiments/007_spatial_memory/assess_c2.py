"""Reload four validation-selected trackers on three sealed 007-C2 groups and common training clips."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from curriculum import Clips
from formal import save, validation_score
from metrics import formal_score
from network import Tracker
from objective import Objective
from train_c2 import BASELINE, NEW, OLD
from trainer_c import infer


NAMES = ("007-C", "A", "B", "C")
GROUPS = ("test", "paired", "diverse")
EVENTS = ("occlusion", "out_of_view")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(out, runs):
    """No test file or test metadata may be opened before this function succeeds."""
    records, initials = {}, set()
    for name, root in runs.items():
        selection = read(root / "selection.json")["selected"]
        protocol = read(root / "protocol.json")
        manifest = read(root / "training_manifest.json")
        epochs = 12 if name in ("007-C", "A") else 48
        with (root / "history.csv").open(encoding="utf-8") as f:
            history = list(csv.DictReader(f))
        if len(history) != epochs or int(history[-1]["updates"]) != 64 * epochs:
            raise ValueError(f"{name} incomplete")
        scores = np.array([validation_score(read(root / f"val_{e:02d}.json")) for e in range(1, epochs+1)])
        np.testing.assert_allclose(scores, [float(r["val_score"]) for r in history], atol=1e-10)
        epoch = selection["epoch"]
        if epoch != 1 + int(np.argmin(scores)) or protocol["seed"] != 71:
            raise ValueError(f"Unexpected choice for {name}")
        if name != "007-C":
            initials.add(protocol["initial_sha256"])
        train = set(range(730000, 730512))
        if name == "C":
            train.update(range(810000, 811536))
        if set(manifest["train"]["seeds"]) != train or set(manifest["val"]["seeds"]) != set(range(740000, 740064)):
            raise ValueError(f"{name} scene isolation failed")
        weights = root / f"epoch_{epoch:02d}.pt"
        records[name] = dict(epoch=epoch, val_score=selection["val_score"], path=str(weights.resolve()),
                             sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    if len(initials) != 1:
        raise ValueError("Initialization mismatch")
    lock = out / "locked.json"
    if lock.exists() and read(lock) != records:
        raise ValueError("The chosen models differ from the prior evaluation")
    if not lock.exists():
        save(lock, records)
    return records


def load_groups():
    """Only the matched texture probe deliberately shares geometry across groups."""
    groups = {}
    for name, start in (("test", 820000), ("paired", 820000), ("diverse", 830000)):
        group = Clips(NEW / name, capacity=64)
        group.load(64, held_out=name == "paired")
        if group.seeds != set(range(start, start + 64)):
            raise ValueError(f"Unexpected {name} seed range")
        freq = Counter(group.kinds)
        if any(freq[k] != 16 for k in EVENTS) or len(freq) != 6:
            raise ValueError(f"Unexpected motion mix {name} {freq}")
        groups[name] = group
    a, b = groups["test"], groups["paired"]
    np.testing.assert_array_equal(a.xy, b.xy)
    np.testing.assert_array_equal(a.vis, b.vis)
    for i in range(64):
        if torch.equal(a.small[i], b.small[i]):
            raise ValueError(f"Identical pixels in texture pair {i}")
        with np.load(a.folder / f"clip_{i:04d}.npz") as u, np.load(b.folder / f"clip_{i:04d}.npz") as v:
            for key in ("seed", "kind", "eye", "axes", "cup", "focal", "anchors", "target_z", "ray_z"):
                np.testing.assert_array_equal(u[key], v[key], err_msg=f"Pair {i}, {key}")
    return groups


def frozen_prediction(path, model, objective, group):
    """Save once. A restart only runs missing predictions."""
    if not path.exists():
        xy, vis = infer(model, objective, group, streaming=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, xy=xy, vis=vis)
        tmp.replace(path)
    with np.load(path) as saved:
        return saved["xy"], saved["vis"]


def scene_errors(group, xy):
    mask = group.vis[:, 1:] == 0
    d = np.linalg.norm(group.xy[:, 1:].astype(float) - xy[:, 1:], axis=-1)
    return np.where(mask, d, 0).sum(axis=(1, 2)), mask.sum(axis=(1, 2))


def paired_difference(first, second):
    """Paired cluster bootstrap. Keep the dependent points and frames of each scene together."""
    total, n = first
    other, m = second
    np.testing.assert_array_equal(n, m)
    ix = np.random.default_rng(107).integers(0, len(n), (5000, len(n)))
    diff = other - total
    delta = diff[ix].sum(axis=1) / n[ix].sum(axis=1)
    return dict(delta_px640=diff.sum()/n.sum(), scene_bootstrap_95=np.percentile(delta, [2.5, 97.5]).tolist(),
                improved_scenes=int((diff < 0).sum()), scenes=len(n))


def row(name, split, r):
    t = r["confusion_matrix"]
    return dict(model=name, split=split, n=r["count"], mean=r["mean_px640"], p50=r["p50_px640"],
                p95=r["p95_px640"], static=r["hold_first"]["mean_px640"],
                shown_accurate=r["accurate_visible_rate"], accuracy=r["visibility_accuracy"],
                **r["recall"], occluded_shown=t[1][0], outside_shown=t[2][0],
                occluded_count=sum(t[1]), outside_count=sum(t[2]),
                recovered=r["recovery"]["all"]["within_0_5s"], events=r["recovery"]["all"]["count"],
                cup_recovered=r["recovery"]["occluded"]["within_0_5s"],
                cup_events=r["recovery"]["occluded"]["count"],
                exit_recovered=r["recovery"]["out_of_view"]["within_0_5s"],
                exit_events=r["recovery"]["out_of_view"]["count"])


def evaluate(out, records):
    groups = load_groups()
    train = Clips(OLD / "train")
    train.load(512)
    save(out / "groups.json", {k: g.summary() for k, g in groups.items()})
    model = Tracker().cuda()
    objective = Objective(torch.ones(3)).cuda()
    rows, errors, predictions = [], {}, {}
    for name, choice in records.items():
        print("Assessing", name, "epoch", choice["epoch"], flush=True)
        model.load_state_dict(torch.load(choice["path"], map_location="cuda", weights_only=True))
        report, predictions[name], errors[name] = {}, {}, {}
        for split, group in {**groups, "common_train": train}.items():
            path = out / f"{name}_{split}.npz"
            xy, vis = frozen_prediction(path, model, objective, group)
            data = formal_score(group.xy, group.vis, xy, vis)
            rows.append(row(name, split, data))
            report[split] = data
            errors[name][split] = scene_errors(group, xy)
            if split in GROUPS:
                predictions[name][split] = (xy, vis)
                data["by_motion"] = {}
                for kind in sorted(set(group.kinds)):
                    idx = np.flatnonzero(np.asarray(group.kinds) == kind)
                    part = formal_score(group.xy[idx], group.vis[idx], xy[idx], vis[idx])
                    part["clip_ids"] = idx.tolist()
                    data["by_motion"][kind] = part
            print(name, split, "mean / p95 px640", round(data["mean_px640"], 3),
                  round(data["p95_px640"], 3), "recall", data["recall"], flush=True)
        save(out / f"{name}_metrics.json", report)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    differences = {f"{x}_to_{y}": {s: paired_difference(errors[x][s], errors[y][s]) for s in GROUPS}
                   for x, y in (("007-C", "A"), ("A", "B"), ("B", "C"), ("007-C", "C"))}
    differences["texture_change"] = {n: paired_difference(errors[n]["test"], errors[n]["paired"]) for n in NAMES}
    save(out / "deltas.json", differences)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    runs = {"007-C": BASELINE, **{k: args.out / k for k in NAMES[1:]}}
    records = freeze(args.out, runs)
    predictions = evaluate(args.out, records)
    from preview_c2 import save_curves, save_test
    save_curves(args.out, runs)
    save_test(args.out, NEW, predictions)


if __name__ == "__main__":
    main()
