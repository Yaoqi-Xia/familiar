"""Run the 007-A pilot or 007-B training-set check. No external camera access."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
SHIFT = np.array([0., 49.], np.float32)


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False, default=str), encoding="utf-8")


def load_first_eight(folder):
    """Only images and initial clicks reach the model. Retain labels separately."""
    images = np.zeros((8, 48, 224, 224, 3), np.uint8)
    xy, vis = [], []
    for i in range(8):
        with np.load(folder / f"clip_{i:02}.npz") as clip:
            for t, frame in enumerate(clip["rgb"]):
                images[i, t, 49:175] = cv2.resize(frame, (224, 126), interpolation=cv2.INTER_AREA)
            xy.append(clip["xy"])
            vis.append(clip["vis"])
    xy, vis = np.stack(xy), np.stack(vis)
    assert xy.shape == (8, 48, 4, 2) and vis.shape == (8, 48, 4) and not vis[:, 0].any()
    return images, xy, vis


def review(folder):
    from preview import save_data_preview
    rows = []
    for i in range(20):
        with np.load(folder / f"clip_{i:02}.npz") as clip:
            rgb, xy, vis = clip["rgb"], clip["xy"], clip["vis"]
            assert rgb.shape == (48, 360, 640, 3) and rgb.dtype == np.uint8
            assert not vis[[0, -1]].any() and np.isfinite(xy).all()
            assert np.isin(vis, [0, 1, 2]).all()
            # Check against an independent depth-buffer sampling, with a 3 mm tolerance.
            in_frame = vis != 2
            blocked = clip["target_z"] - clip["pixel_z"] > .003
            disagreements = int(((blocked != (vis == 1)) & in_frame).sum())
            counts = np.bincount(vis.ravel(), minlength=3)
            rows.append(dict(clip=i, seed=int(clip["seed"]), kind=str(clip["kind"]),
                             visible=int(counts[0]), occluded=int(counts[1]), outside=int(counts[2]),
                             depth_disagreements=disagreements))
    assert len(set(row["seed"] for row in rows)) == 20
    sums = {k: sum(r[k] for r in rows) for k in ("visible", "occluded", "outside", "depth_disagreements")}
    save(folder / "data.json", dict(totals=sums, clips=rows))
    print("Labels:", sums)
    save_data_preview(folder, folder)


def experiment(args, output):
    import torch
    from fit import fit
    from metrics import recovery_events, score
    from network import Tracker
    from objective import Objective
    from preview import save_predictions

    if not torch.cuda.is_available():
        raise RuntimeError("007-B requires CUDA for the proposed training budget")
    torch.manual_seed(args.seed)
    model = Tracker().cuda()
    images, original, vis = load_first_eight(args.data)
    rgb = torch.from_numpy(images).cuda().permute(0, 1, 4, 2, 3).float() / 127.5 - 1
    truth = torch.from_numpy((original + .5) * .35 - .5 + SHIFT).cuda()
    clicks = truth[:, 0].clone()
    classes = torch.from_numpy(vis).cuda().long()
    freq = torch.bincount(classes.flatten(), minlength=3)
    weights = (freq[0] / freq.clamp_min(1)).sqrt().clamp_max(8.)
    objective = Objective(weights).cuda()
    config = dict(parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, options=vars(args), class_weights=weights.tolist())
    print(config, flush=True)
    save(output / "config.json", config)
    checkpoint = args.weights or output / "tracker.pt"
    if not args.weights:
        timer = fit(model, objective, (rgb, clicks, truth, classes), output, args.steps,
                    args.micro, not args.eager, args.truncate)
        save(output / "timing.json", timer)
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
    model.eval()
    decoded = []
    with torch.inference_mode():
        # A single call per time step, eight independent video streams in parallel.
        carry = None
        for t in range(rgb.size(1)):
            values, carry = model(rgb[:, t:t + 1], clicks, carry)
            decoded.append(objective.decode(values))
    points, states = (torch.cat(xs, 1).cpu().numpy() for xs in zip(*decoded))
    points = (points + .5 - SHIFT) / .35 - .5
    report = score(original, vis, points, states)
    report["returns"] = recovery_events(original, vis, points, states)
    report["by_clip"] = [
        score(*[a[i:i+1] for a in (original, vis, points, states)]) for i in range(len(vis))
    ]
    report["passed"] = (report["mean_px224"] < 2 and report["visibility_accuracy"] > .98
                        and report["identity"]["pairs_predicted_within_2px224"] == 0)
    np.savez(output / "predictions.npz", xy=points, vis=states)
    save(output / "metrics.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "by_clip"}, indent=2), flush=True)
    save_predictions(args.data, output, points, states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("A", "review", "B"))
    parser.add_argument("--data", type=Path, default=ROOT / "pilot_a")
    parser.add_argument("--weights", type=Path, help="replay an existing tracker.pt on clips 00-07")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--micro", type=int, choices=(1, 2), default=2)
    parser.add_argument("--truncate", type=int, choices=(16, 32, 48), default=16)
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph capture")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("At least two steps are required")
    if args.stage == "A":
        from scene import generate
        generate(args.data)
    if args.stage in ("A", "review"):
        review(args.data)
    else:
        output = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True)
        print("Results:", output, flush=True)
        experiment(args, output)


if __name__ == "__main__":
    main()
