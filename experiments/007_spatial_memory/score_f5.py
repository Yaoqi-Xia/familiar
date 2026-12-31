"""Paired scene statistics for frozen anchor trials. No ground-truth intervention in scoring."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .cases_f5 import CM, PX, LENGTH, OUT
else:
    from cases_f5 import CM, PX, LENGTH, OUT


def metrics(x):
    x = np.asarray(x, dtype=float)
    return dict(n=x.size, mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), within5=float((x < 5.).mean()))


def difference(x, y, draws):
    """Use equal-weight paired scenes and keep all directions from a scene together."""
    delta = np.asarray(x - y, dtype=float)
    scenes = delta.reshape(len(delta), -1).mean(1)
    samples = scenes[draws].mean(1)
    return dict(delta=float(scenes.mean()), ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                improved_over_half_px=float((delta < -.5).mean()),
                worse_over_half_px=float((delta > .5).mean()))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def evaluate(out):
    frozen = json.loads((out / "frozen.json").read_text())
    assert frozen["before"] == frozen["after"]
    with np.load(out / "cases.npz") as f:
        rig = f["rig"]
    with np.load(out / "reset.npz") as f:
        events, pred = f["events"], f["pred"]
    with np.load(out / "trials.npz") as f:
        trials = dict(f)
    with np.load(out / "endpoints.npz") as f:
        end = dict(f)
    reports = {}
    draws = np.random.default_rng(70500).integers(len(rig), size=(10000, len(rig)))
    for i, arm in enumerate(frozen["arms"]):
        g = trials["grid"][i]
        magnitude = norm(end["grid_truth"] - end["grid_click"]).reshape(g.shape)
        ratio = g / magnitude
        report = dict(grid=dict(total=metrics(g), mean=g.mean((0, 1)).tolist(),
                                mean_fraction=ratio.mean((0, 1)).tolist(),
                                displacement=magnitude.mean((0, 1)).tolist()))
        grid = report["grid"]
        grid["rows"] = {name: dict(error=metrics(g[..., j, :]), mean_travel=float(magnitude[..., j, :].mean()),
                                    fraction=float(ratio[..., j, :].mean()))
                        for j, name in enumerate(("far", "middle", "near"))}
        grid["near_minus_far"] = difference(g[..., 2, :], g[..., 0, :], draws)
        grid["near_minus_far_fraction"] = difference(ratio[..., 2, :], ratio[..., 0, :], draws)
        edge = g.reshape(len(rig), 8, 9)
        grid["ring_minus_center"] = difference(np.delete(edge, 4, 2).mean(-1), edge[:, :, 4], draws)
        for key, values in (("dist", CM), ("pixels", PX), ("path", LENGTH)):
            error = trials[key][i]
            table = {str(size): metrics(error[..., j]) for j, size in enumerate(values)}
            table["last_minus_first"] = difference(error[..., -1], error[..., 0], draws)
            table["by_rig"] = {name: error[rig == name].mean((0, 1)).tolist()
                               for name in ("fixed", "varied")}
            if key == "path":
                shift = norm(end[key][i] - end[key][i, :, :, :1])
                table["prediction_shift"] = [metrics(v) for v in np.moveaxis(shift, -1, 0)]
            else:
                direction = end[key + "_truth"] - end[key + "_click"]
                size = norm(direction)
                vec = end[key][i] - end[key + "_truth"]
                along = (vec * direction).sum(-1) / size
                across = (vec * np.stack([-direction[..., 1], direction[..., 0]], -1)).sum(-1) / size
                table["mean_abs_along"] = np.abs(along).mean((0, 1)).tolist()
                table["mean_abs_across"] = np.abs(across).mean((0, 1)).tolist()
                table["fraction"] = (error / size).mean((0, 1)).tolist()
            report[key] = table
        r = trials["reset"][i]
        report["reset"] = {}
        for j, method in enumerate(frozen["policies"]):
            e = r[:, :, j]
            mask = events[i, :, :, j]
            switched = pred[i, :, :, j][mask]
            missed = ((switched < 0) | (switched >= [640, 360])).any(axis=-1)
            table = dict(full=metrics(e), reset_count=float(mask.sum(-1).mean()),
                         outside=int(missed.sum()), turns=[metrics(e[..., t]) for t in (39, 79, 119, 159)])
            for k, v in (("full", e.mean(-1)-r[:, :, 0].mean(-1)), ("turn1", e[..., 39]-r[:, :, 0, 39]),
                         ("return2", e[..., -1]-r[:, :, 0, -1])):
                table[k + "_vs_fixed"] = difference(v, 0, draws)
            report["reset"][method] = table
        # The first outbound leg holds the start fixed while changing the endpoint.
        report["fixed_origin"] = {str(size): metrics(r[..., 0, size-1]) for size in CM}
        reports[arm] = report
    payload = dict(scenes=len(rig), directions=8, bootstrap_draws=len(draws), results=reports)
    (out / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    summary = evaluate(parser.parse_args().out)
    for arm, report in summary.items():
        print(arm, "Far minus near distance", report["dist"]["last_minus_first"])
        print("Long minus direct path", report["path"]["last_minus_first"])
        for key in ("self10", "self50"):
            print(key, "minus fixed", report["reset"][key]["full_vs_fixed"])
