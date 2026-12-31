"""007-D memory ablation. Keep the static frame-zero reference in every arm."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from assess_c2 import GROUPS, load_groups, read
from curriculum import Clips
from formal import ROOT, save, validation_score
from memory_d import FROZEN, IndependentFrames, stream
from metrics import formal_score
from network import Tracker
from objective import Objective
from train_c2 import NEW, train
from window_d import HORIZONS, predict_windows


C2 = ROOT / "c2_20261226"
ARMS = (*FROZEN, "retrained")
SPLITS = (*GROUPS, "fresh")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline():
    lock = read(C2 / "locked.json")["C"]
    checkpoint = C2 / "C" / "epoch_48.pt"
    if lock["epoch"] != 48 or digest(checkpoint) != lock["sha256"]:
        raise ValueError("The baseline must be the locked 007-C2 C checkpoint")
    return checkpoint


def tracker(path):
    model = Tracker().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return model


@torch.inference_mode()
def predict(model, objective, group, mode):
    coords, states = [], []
    for ids in np.arange(len(group.kinds)).reshape(-1, 8):
        rgb, positions, _ = group.batch(ids)
        clicks = positions[:, 0].clone()
        outputs = stream(model, rgb, clicks, mode)
        xy, vis = (torch.cat(x, dim=1) for x in zip(*(objective.decode(y) for y in outputs)))
        coords.append(xy)
        states.append(vis)
    xy = torch.cat(coords).cpu().numpy()
    xy[..., 1] -= 49
    return (xy + .5) / .35 - .5, torch.cat(states).cpu().numpy()


def evaluate(root, groups, model, arms):
    decode = Objective(torch.ones(3)).cuda()
    for split, group in groups.items():
        for arm in arms:
            path = root / f"{arm}_{split}.npz"
            if path.is_file():
                with np.load(path) as stored:
                    xy, vis = stored["xy"], stored["vis"]
            else:
                xy, vis = predict(model, decode, group, arm if arm in FROZEN else "reset")
            if not np.isfinite(xy).all() or xy.shape != group.xy.shape or vis.shape != group.vis.shape:
                raise ValueError(f"Invalid output in {split} {arm}")
            if arm == "full" and split in GROUPS:
                with np.load(C2 / f"C_{split}.npz") as saved:
                    np.testing.assert_allclose(xy, saved["xy"], rtol=0., atol=.01)
                    np.testing.assert_array_equal(vis, saved["vis"])
                    print("Baseline max pixel difference", split, np.max(abs(xy-saved["xy"])), flush=True)
            if arm in FROZEN and arm != "full":
                n = 1 if arm == "reset" else 2
                with np.load(root / f"full_{split}.npz") as full:
                    np.testing.assert_array_equal(xy[:, :n], full["xy"][:, :n])
                    np.testing.assert_array_equal(vis[:, :n], full["vis"][:, :n])
            if not path.exists():
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez(f, xy=xy, vis=vis)
                temp.replace(path)
            score = formal_score(group.xy, group.vis, xy, vis)
            print(split, arm, f"{score['mean_px640']:.3f} px", "recall",
                  [round(x, 3) for x in score["recall"].values()],
                  "timely", score["recovery"]["all"]["within_0_5s"], flush=True)


def frozen(root):
    path = baseline()
    run = dict(baseline_sha256=digest(path), modes=list(FROZEN), groups=list(GROUPS),
               precision="FP32", batch=8, recurrent_reference="post-update t=0 for first and partial arms",
               reset="reference and learned slots before frame-zero update")
    manifest = root / "frozen.json"
    if manifest.exists() and read(manifest) != run:
        raise ValueError("Frozen run changed")
    save(manifest, run)
    evaluate(root, load_groups(), tracker(path), FROZEN)


def fit_control(root, resume):
    baseline()
    train("C", root / "independent", resume, model_factory=IndependentFrames, match=C2 / "C")


def lock(root):
    """Issue a joint lock before opening the fresh confirmation sample."""
    base = baseline()
    control = root / "independent"
    if read(root / "frozen.json")["baseline_sha256"] != digest(base):
        raise ValueError("Frozen baseline mismatch")
    protocol = read(control / "protocol.json")
    if protocol.pop("model") != "IndependentFrames":
        raise ValueError("Control has the wrong training mode")
    protocol.pop("matched_to")
    if protocol != read(C2 / "C" / "protocol.json"):
        raise ValueError("Protocol mismatch")
    for name in ("plan.npy", "training_manifest.json"):
        if digest(control / name) != digest(C2 / "C" / name):
            raise ValueError(f"Data mismatch for {name}")
    with (control / "history.csv").open(encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    if len(history) != 48 or int(history[-1]["updates"]) != 3072:
        raise ValueError("Incomplete control")
    scores = [validation_score(read(control / f"val_{epoch:02d}.json")) for epoch in range(1, 49)]
    np.testing.assert_allclose(scores, [float(r["val_score"]) for r in history])
    best = int(np.argmin(scores)) + 1
    if best != read(control / "selection.json")["selected"]["epoch"]:
        raise ValueError("Validation choice differs from training record")
    path = control / f"epoch_{best:02d}.pt"
    record = dict(baseline=digest(base), retrained=digest(path), selected_epoch=best,
                  last_epoch_hash=digest(control / "epoch_48.pt"), modes=list(ARMS),
                  horizons=list(HORIZONS), splits=list(SPLITS), fresh_seeds=[840000, 840063])
    target = root / "lock.json"
    if target.exists() and read(target) != record:
        raise ValueError("Cannot reuse an evaluation with a different checkpoint or protocol")
    save(target, record)
    print(f"Locked full C and independent-frame epoch {best}", flush=True)
    return base, path, best


def window_probe(root, groups, model, *, repeat=False):
    """Compare the zero and full-history branches against independent serial replays."""
    objective = Objective(torch.ones(3)).cuda()
    checks = {}
    for split, group in groups.items():
        checks[split] = {}
        for arm, (xy, vis) in predict_windows(model, objective, group, repeat=repeat).items():
            if arm in ("first", "full"):
                with np.load(root / f"{arm}_{split}.npz") as stored:
                    diff = np.linalg.norm(stored["xy"] - xy, axis=-1)
                    wrong = int((vis != stored["vis"]).sum())
                checks[split][arm] = dict(max_px=float(diff.max()), mean_px=float(diff.mean()),
                                         over_001px=int((diff > .01).sum()), state_changes=wrong)
                if wrong or diff.max() > .01:
                    raise ValueError(f"Window control failed {split} {arm} {checks[split][arm]}")
            else:
                np.savez(root / f"{arm}_{split}.npz", xy=xy, vis=vis)
        print("Window controls", split, checks[split], flush=True)
    save(root / ("copy_checks.json" if repeat else "window_checks.json"), checks)


def render(root):
    from chart_d import save_chart
    from preview_d import save_test
    save_chart(root)
    predictions = {}
    for arm in ("full", "first", "retrained"):
        predictions[arm] = {}
        for split in GROUPS:
            with np.load(root / f"{arm}_{split}.npz") as saved:
                predictions[arm][split] = (saved["xy"], saved["vis"])
    save_test(root, NEW, predictions)


def assess(root, *, copy_only=False):
    from score_d import summarize
    base, path, selected = lock(root)
    fresh = Clips(ROOT / "data_d" / "fresh", capacity=64)
    fresh.load(64, held_out=False)
    if fresh.seeds != set(range(840000, 840064)):
        raise ValueError("Unexpected confirmation data")
    save(root / "fresh.json", fresh.summary())
    groups = {**load_groups(), "fresh": fresh}
    baseline_model = tracker(base)
    if not copy_only:
        evaluate(root, groups, baseline_model, FROZEN)
        evaluate(root, groups, tracker(path), ["retrained"])
        window_probe(root, groups, baseline_model)
    arms = list(ARMS)
    if selected != 48:
        evaluate(root, groups, tracker(path.parent / "epoch_48.pt"), ["last_epoch"])
        arms.append("last_epoch")
    window_probe(root, groups, baseline_model, repeat=True)
    summarize(root, groups, [*arms, *(f"last{k}" for k in HORIZONS), *(f"copy{k}" for k in HORIZONS)])
    if not copy_only:
        render(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("frozen", "train", "assess", "render", "copies"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    if args.action == "frozen":
        frozen(args.out)
    elif args.action == "train":
        fit_control(args.out, args.resume)
    elif args.action == "render":
        render(args.out)
    else:
        assess(args.out, copy_only=args.action == "copies")


if __name__ == "__main__":
    main()
