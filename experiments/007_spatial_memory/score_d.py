"""Compare the same visible points, hidden intervals and returns across memory interventions."""

import csv
import json

import numpy as np

from metrics import formal_score


def per_scene(group, xy, state):
    """All totals use scene as the resampling unit. Label classes never reach the model."""
    truth = group.vis
    error = np.linalg.norm(group.xy.astype(float) - xy, axis=-1)
    visible = truth == 0
    visible[:, 0] = False
    regular = ~np.isin(group.kinds, ("occlusion", "out_of_view"))
    steady = visible & regular[:, None, None]
    shown = state == 0
    accurate = shown & visible & (error <= 2.5)
    returned = visible & (np.roll(truth, 1, axis=1) != 0)

    def totals(values, mask):
        return np.where(mask, values, 0.).sum(axis=(1, 2)), mask.sum(axis=(1, 2))

    # Mean absolute error of each estimated inter-frame displacement.
    # Low static bias alone does not imply a stable track.
    next_step = visible[:, 1:] & visible[:, :-1]
    step_error = np.linalg.norm(np.diff(xy.astype(float) - group.xy, axis=1), axis=-1)
    metrics = {
        "mean_px640": totals(error, visible),
        "regular_px640": totals(error, steady),
        "step_error_px640": totals(step_error, next_step),
        "first_return_px640": totals(error, returned),
        "visible_recall": totals(shown, visible),
        "occlusion_recall": totals(state == 1, truth == 1),
        "exit_recall": totals(state == 2, truth == 2),
        "accurate_display": totals(accurate, visible),
    }
    # Also count a stricter event. During the whole preceding hidden interval
    # there must be no visible overlay, then a timely, accurately placed return.
    events = []
    for i, t, j in np.argwhere(returned):
        start = t-1
        while start > 0 and truth[i, start-1, j] != 0:
            start -= 1
        end = t
        while end < min(t+8, truth.shape[1]) and visible[i, end, j]:
            end += 1
        hidden = not shown[i, start:t, j].any()
        timely = bool(accurate[i, t:end, j].any())
        events.append(dict(clip=int(i), point=int(j), frame=int(t), source=int(truth[i, t-1, j]),
                           length=int(t-start), suppressed=hidden, returned=timely, clean=hidden and timely,
                           error_px640=float(error[i, t, j])))
    for category, select in {
            "all": lambda e: True, "blocked": lambda e: e["source"] == 1,
            "outside": lambda e: e["source"] == 2, "short": lambda e: e["length"] <= 7,
            "long": lambda e: e["length"] > 7}.items():
        group_events = [e for e in events if select(e)]
        ids = [e["clip"] for e in group_events]
        for field in ("clean", "returned", "suppressed", "error_px640"):
            numerator = np.bincount(ids, weights=[e[field] for e in group_events], minlength=len(truth))
            metrics[f"{category}_{field}"] = (numerator, np.bincount(ids, minlength=len(truth)))
    return metrics, events


def aggregate(pair):
    return float(pair[0].sum()/pair[1].sum()) if pair[1].sum() else None


def contrast(full, control, samples):
    """Full C minus comparator. Negative error and positive recall favor C."""
    a, n = full
    b, m = control
    np.testing.assert_array_equal(n, m)
    diff = a - b
    count = n[samples].sum(axis=1)
    valid = count > 0
    if not valid.any():
        return None
    boot = diff[samples].sum(axis=1)[valid] / count[valid]
    return dict(full_minus_control=float(diff.sum()/n.sum()),
                interval_95=np.percentile(boot, [2.5, 97.5]).tolist(),
                scenes=int((n > 0).sum()), full_smaller=int((diff < 0).sum()),
                full_larger=int((diff > 0).sum()))


def summarize(out, groups, arms):
    rows = []
    contrasts = {}
    for split, group in groups.items():
        samples = np.random.default_rng(7007).integers(0, len(group.vis), size=(5000, len(group.vis)))
        contrasts[split] = {}
        suffixes = {}
        for arm in arms:
            with np.load(out / f"{arm}_{split}.npz") as saved:
                xy, state = saved["xy"], saved["vis"]
            report = formal_score(group.xy, group.vis, xy, state)
            stats, events = per_scene(group, xy, state)
            np.testing.assert_allclose(aggregate(stats["mean_px640"]), report["mean_px640"])
            assert sum(e["returned"] for e in events) == report["recovery"]["all"]["within_0_5s"]
            if arm == "full":
                reference = stats
            else:
                contrasts[split][arm] = {k: contrast(reference[k], v, samples) for k, v in stats.items()}
            if arm.startswith("last") and arm[4:].isdigit():
                suffixes[arm[4:]] = stats
            if arm.startswith("copy"):
                comparison = {}
                for k, v in stats.items():
                    result = contrast(suffixes[arm[4:]][k], v, samples)
                    if result is not None:
                        result["history_minus_copies"] = result.pop("full_minus_control")
                        result["history_smaller"] = result.pop("full_smaller")
                        result["history_larger"] = result.pop("full_larger")
                    comparison[k] = result
                contrasts[split][f"history_vs_{arm}"] = comparison
            report["intervals"] = events
            report["diagnostics"] = {k: aggregate(v) for k, v in stats.items()}
            report["counts"] = {k: int(v[1].sum()) for k, v in stats.items()}
            (out / f"{arm}_{split}.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
            matrix = report["confusion_matrix"]
            rows.append(dict(split=split, arm=arm, p50_px640=report["p50_px640"],
                             p95_px640=report["p95_px640"], **report["diagnostics"],
                             occluded_shown=matrix[1][0], occluded=sum(matrix[1]),
                             outside_shown=matrix[2][0], outside=sum(matrix[2]),
                             timely=sum(e["returned"] for e in events),
                             clean=sum(e["clean"] for e in events), returns=len(events)))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "paired_deltas.json").write_text(json.dumps(contrasts, allow_nan=False, indent=2), encoding="utf-8")
    return rows
