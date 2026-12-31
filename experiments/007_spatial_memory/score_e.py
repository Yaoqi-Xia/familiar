"""Score every visible point and keep missing returns explicit in the 007-E reports."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


ARMS = ("E0", "E1", "E2", "E3", "E4")


def number(values, stat=np.mean):
    return float(stat(values)) if len(values) else None


def p95(values):
    return number(values, lambda v: np.percentile(v, 95))


def errors(xy, truth):
    delta = xy.astype(np.float64)[:, 1:] - truth[:, 1:]
    return np.linalg.norm(delta, axis=-1), np.linalg.norm(np.diff(delta, axis=1), axis=-1)


def metrics(truth, xy, vis, initialized, times, base):
    """Score P x T x Q with shared denominators. E1 has NaNs only on missing predictions."""
    shown = vis[:, 1:] == 0
    err, step = errors(xy, truth)
    ok = np.isfinite(err)
    if (shown & ~ok).any():
        raise ValueError("Visible NaN")
    matched = err[ok]
    take = step[np.isfinite(step)]
    raw = np.linalg.norm(np.diff(xy[:, 1:], axis=1), axis=-1)
    reference = base[:, 1:].astype(float) - truth[:, 1:]
    change = err - np.linalg.norm(reference, axis=-1)
    fixed = np.linalg.norm(xy[:, 1:] - base[:, 1:], axis=-1)
    large = np.max(abs(reference), axis=-1) > 48
    last = err[:, -1]
    return dict(scenes=len(truth), queries=initialized.size, init_ok=int(initialized.sum()),
                points=ok.size, predicted=int(ok.sum()), shown=int(shown.sum()),
                coverage=float(shown.mean()), full_tracks=float(shown.all(axis=1).mean()),
                hit5=float((shown & (err <= 5)).mean()), hit2_5=float((shown & (err <= 2.5)).mean()),
                mean=number(matched), p50=number(matched, np.median), p95=p95(matched),
                max_error=number(matched, np.max), step_pairs=len(take), step=number(take),
                p95_step=p95(take), max_step_error=number(take, np.max),
                max_jump=number(raw[np.isfinite(raw)], np.max),
                last=number(last[np.isfinite(last)]), last_p95=p95(last[np.isfinite(last)]),
                coarse_outside=float(large.mean()), changed=float((fixed > .01).mean()),
                worse=float((change > 0).mean()) if ok.all() else None,
                worse_1px=float((change > 1).mean()) if ok.all() else None,
                mean_in=number(err[ok & ~large]), mean_out=number(err[ok & large]),
                ms=number(times), p95_ms=p95(times), fps=float(1000/times.mean()))


def contrasts(values):
    """Resample complete scenes to keep four tracks and consecutive frames together."""
    groups = len(values["truth"])
    draws = np.random.default_rng(7107).integers(groups, size=(5000, groups))
    summaries = {}
    for arm in ARMS:
        err, step = errors(values[arm + "_xy"], values["truth"])
        shown = values[arm + "_vis"][:, 1:] == 0
        result = {"hit5": shown & (err <= 5)}
        if arm != "E1":
            result.update(mean=err, step=step)
        summaries[arm] = {k: v.mean((1, 2)) for k, v in result.items()}
    report = {}
    for name, ctrl in (("E1","E0"), ("E2","E0"), ("E3","E0"), ("E4","E0"),
                       ("E3","E2"), ("E4","E3")):
        pair = {}
        for metric, value in summaries[name].items():
            diff = value - summaries[ctrl][metric]
            pair[metric] = dict(delta=diff.mean(), smaller=int((diff < 0).sum()),
                                larger=int((diff > 0).sum()),
                                ci95=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist())
        report[f"{name}_minus_{ctrl}"] = pair
    return report


def failure_audit(values):
    """Post-hoc diagnostics on scored outputs. The oracle has no deployment role."""
    truth = values["truth"]
    raw = values["E0_xy"]
    coarse, _ = errors(raw, truth)
    outside = abs(raw[:, 1:] - truth[:, 1:]).max(-1) > 48
    audit = {}
    for arm in ("E3", "E4"):
        err, step = errors(values[arm+"_xy"], truth)
        gate = values[arm+"_conf"][:, 1:]
        bad = err > 15
        audit[arm] = dict(over15=int(bad.sum()), outside_window=int((bad & outside).sum()),
                          gate_above_08=int((bad & (gate > .8)).sum()),
                          repaired=int((~bad & (coarse > 15)).sum()),
                          introduced=int((bad & (coarse <= 15)).sum()),
                          oracle_choose_e0_or_refinement_p95=p95(np.minimum(coarse, err).ravel()),
                          steps_over15=int((step > 15).sum()),
                          by_surface={str(k): int(bad[values["surface"]==k].sum())
                                      for k in np.unique(values["surface"])})
    return audit


def qualify(row, advanced=False):
    limits = [2, 1.5, 2.5, 1., .995, 60] if advanced else [5, 3, 15, 2., .99, 30]
    failed = []
    for key, target in zip(["mean","p50","p95","step","coverage","fps"], limits):
        x = row[key]
        if x is None or not (x >= target if key == "fps" else x > target if key == "coverage" else x < target):
            failed.append(key)
    return failed


def score(out):
    rows, tests = [], {}
    for split, count in (("test", 128), ("static", 8), ("long", 8)):
        columns = defaultdict(list)
        for i in range(count):
            with np.load(out / split / f"clip_{i:04d}.npz") as d:
                for key in d.files:
                    columns[key].append(d[key])
        values = {key: np.stack(v) for key, v in columns.items()}
        if split == "test":
            tests["paired"] = contrasts(values)
            tests["posthoc"] = failure_audit(values)
        names = {"all": np.ones(count, bool)}
        for key in ("kind", "surface"):
            for k in sorted(set(values[key])):
                if k != split:
                    names[str(k)] = values[key] == k
        travel = np.linalg.norm(values["truth"] - values["truth"][:, :1], axis=-1)
        if split == "test":
            names["large_motion"] = travel.max(axis=(1, 2)) >= 90
        for group, ids in names.items():
            if not ids.any():
                continue
            for i, name in enumerate(ARMS):
                xy, vis = values[name+"_xy"][ids], values[name+"_vis"][ids]
                init = values["initialized"][ids] if name == "E1" else np.ones_like(vis[:, 0], bool)
                if name != "E1":
                    assert np.isfinite(xy).all() and np.array_equal(vis, values["E0_vis"][ids])
                else:
                    assert np.array_equal(np.isnan(xy).all(-1), vis != 0)
                row = metrics(values["truth"][ids], xy, vis, init, values["ms"][ids, :, i],
                              values["E0_xy"][ids])
                rows.append(dict(split=split, group=group, arm=name, **row))
                if group == "all":
                    print(split, name, {k: round(row[k], 4) if row[k] is not None else None
                                       for k in ("mean", "p50", "p95", "step", "coverage", "hit5", "fps")})
                    if split == "test":
                        tests[name] = dict(prototype_failed=qualify(row),
                                           advanced_failed=qualify(row, True))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "acceptance.json").write_text(json.dumps(tests, allow_nan=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    score(p.parse_args().out)
