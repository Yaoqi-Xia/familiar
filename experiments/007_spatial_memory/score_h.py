"""Reconstruct the 007-H test metrics from immutable predictions and simulator labels."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .tracks_h import OUT, COUNTS, source, path
else:
    from tracks_h import OUT, COUNTS, source, path


G = ("G2", "G3", "Multi")
H = ("H1", "H2", "H3", "H4", "H5i", "H5n")
RETRIEVAL = ("H4", "H5i", "H5n")
SPLITS = ("test", "long", "reg", "reglong", "unseen")
OLD = OUT.parent / "joint_20261227"
RESAMPLES = 10_000
SEED = 73008


def norm(a):
    return np.linalg.norm(a, axis=-1)


def average(a):
    return float(np.mean(a)) if len(a) else None


def p95(a):
    return float(np.percentile(a, 95)) if len(a) else None


def checks(x, y, name):
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError(f"Invalid predicted coordinates for {name}")
    if norm(x[0] - y[0]) > .005:
        raise ValueError(f"Wrong initial click for {name}")


def collect(split, i, labels, pred, old=None):
    """Keep the four matched 007-G conditions separate. Other clips have a single test path."""
    regression = old is not None
    xy = labels["xy"].astype(float)
    truth = xy[3] if regression else xy
    anchor = xy[1] if regression else labels["anchor"]
    pair = -1 if regression else int(labels["pair"])
    kind = str(labels["special"] if regression else labels["kind"])
    n = len(truth) - 1
    commands = labels["actions"]
    if (commands.shape != (n, 2) or anchor.shape != truth.shape or not np.isfinite(truth).all()
            or not np.isfinite(anchor).all() or int(labels["fps"]) != 15):
        raise ValueError("Invalid action or label stream")
    outside = np.any((anchor[1:] < 0.) | (anchor[1:] > [639., 359.]), axis=1)
    active = np.flatnonzero(norm(commands) > 1e-6)
    hold = np.zeros(n, bool)
    if kind == "hold" and active.size:
        hold[active[-1]+1:] = True
    sides = np.zeros(n, int)
    if outside.any():
        # Equal adjacent windows of up to twelve steps around the first loss of the origin.
        first = np.flatnonzero(outside)[0]
        run = np.flatnonzero(~outside[first:])
        k = min(12, first, run[0] if len(run) else n-first)
        sides[first-k:first] = -1
        sides[first:first+k] = 1
    switch = pred["switch"]
    if switch.shape != (n+1,):
        raise ValueError("Invalid switch mask")
    row = dict(truth=truth, n=n, kind=kind, cluster=pair if pair >= 0 else -1-i, exit=outside,
               far=norm(truth[1:] - anchor[1:]) >= 150., hold=hold, sides=sides,
               switch=switch[1:].astype(bool), xy={}, confidence={}, valid={}, controls={})
    for arm in G + H:
        points = pred[arm].astype(float)
        checks(points, truth, arm)
        row["xy"][arm] = points
        if arm in H:
            score, valid = pred[arm+"_conf"], pred[arm+"_valid"]
            if score.shape != (n+1,) or valid.shape != (n+1,) or not np.isin(valid, [0, 1]).all():
                raise ValueError(f"Invalid quality arrays for {arm}")
            if not np.isfinite(score[1:]).all() or not ((score[1:] >= 0.) & (score[1:] <= 1.)).all():
                raise ValueError(f"Invalid confidence for {arm}")
            row["confidence"][arm] = score[1:].astype(float)
            row["valid"][arm] = valid[1:].astype(bool)
        if regression:
            row["controls"][arm] = {}
            if arm in G:
                np.testing.assert_allclose(points, old[arm][i, 3], atol=.005, rtol=0)
            for j, name in enumerate("ABC"):
                alt = old[arm][i, j] if arm in G else pred[arm+"_"+name]
                checks(alt, xy[j], arm + name)
                row["controls"][arm][name] = alt.astype(float) - xy[j]
            row["controls"]["G1"] = {"C": old["G1"][i, 2] - xy[2]}
    if split == "test":
        for key in ("erase", "noread"):
            a = pred[key].astype(float)
            checks(a, truth, key)
            row["xy"][key] = a
        np.testing.assert_allclose(row["xy"]["erase"][:n//2+1], row["xy"]["H4"][:n//2+1],
                                   atol=.005, rtol=0, err_msg="Erasure affected pre-intervention frames")
    return row


def read(out, split):
    old = None
    if split in ("reg", "reglong"):
        archive = OLD / ("test.npz" if split == "reg" else "long.npz")
        with np.load(archive) as z:
            old = {key: z[key] for key in G + ("G1",)}
    rows = []
    for i in range(COUNTS[split]):
        file = path(out / "pred" / split, i)
        try:
            with np.load(source(split, i)) as labels, np.load(file) as predictions:
                rows.append(collect(split, i, labels, predictions, old))
        except Exception as exc:
            raise ValueError(f"Failed to score {file}") from exc
    return rows


def matched(rows, arm):
    """Mean pairwise disagreement of three starts ending on one contact at one view."""
    groups = {}
    for row in rows:
        if row["cluster"] >= 0:
            groups.setdefault(row["cluster"], []).append(row)
    distances = []
    for group in groups.values():
        truth = np.stack([row["truth"][-1] for row in group])
        if len(group) != 3 or norm(truth - truth[0]).max() > .005:
            raise ValueError("Mismatched triple of endpoints")
        targets = np.stack([row["xy"][arm][-1] for row in group])
        distances.extend(norm(targets - np.roll(targets, 1, axis=0)))
    return average(distances), len(groups)


def control(rows, arm, case):
    residual = np.stack([r["controls"][arm][case] for r in rows])
    error = norm(residual[:, 1:])
    return dict(mean=float(error.mean()), p95=p95(error), step=float(norm(np.diff(residual, axis=1)).mean()))


def summarize(rows, arm):
    """Pool post-click steps, retaining every failed estimate. Average endpoints per clip."""
    residual = [r["xy"][arm]-r["truth"] for r in rows]
    errors = [norm(err[1:]) for err in residual]
    d = np.concatenate(errors)
    step = np.concatenate([norm(np.diff(err, axis=0)) for err in residual])
    actual = np.concatenate([np.diff(r["truth"], axis=0) for r in rows])
    estimate = np.concatenate([np.diff(r["xy"][arm], axis=0) for r in rows])
    active = norm(actual) >= 1.
    product = (actual * estimate).sum(-1)
    correct = (norm(estimate) > 0.) & (product >= 2**-.5 * norm(actual) * norm(estimate))
    ends = np.array([e[-1] for e in errors])
    kinds = np.array([r["kind"] for r in rows])
    steps = np.array([r["n"] for r in rows])
    stats = dict(n=len(d), clips=len(rows), mean=average(d), median=float(np.median(d)), p95=p95(d),
                 step=average(step), step95=p95(step), jump20=average(step > 20.),
                 angle45=average(correct[active]), active=int(active.sum()), within5=average(d < 5.),
                 end=average(ends), loop_end=average(ends[kinds == "loop"]), maximum=float(d.max()))
    stats["by_kind"] = {str(k): average(d[np.repeat(kinds == k, steps)]) for k in np.unique(kinds)}
    for k in ("exit", "far", "hold"):
        mask = np.concatenate([r[k] for r in rows])
        stats[k], stats[k+"_n"] = average(d[mask]), int(mask.sum())
    diffs = [e[r["sides"] == 1].mean() - e[r["sides"] == -1].mean()
             for e, r in zip(errors, rows) if r["sides"].any()]
    stats["exit_growth"], stats["exit_windows"] = average(diffs), len(diffs)
    stats["matched"], stats["triples"] = matched(rows, arm)
    if arm in RETRIEVAL:
        switch = np.concatenate([r["switch"] for r in rows])
        stats["switch95"], stats["switch_n"] = p95(step[switch]), int(switch.sum())
    if arm in H:
        conf = np.concatenate([r["confidence"][arm] for r in rows])
        valid = np.concatenate([r["valid"][arm] for r in rows])
        sure = conf >= .8
        stats["valid"] = average(valid)
        stats["confidence"] = dict(mean=average(conf), brier=average((conf - (d < 5.))**2),
                                   high_n=int(sure.sum()), high_accuracy=average(d[sure] < 5.),
                                   invalid_mean=average(d[~valid]))
    if rows[0]["controls"]:
        stats["controls"] = {case: control(rows, arm, case) for case in "ABC"}
    stats["seconds"] = {}
    for count in np.unique(steps):
        clips = (steps == count)
        pick = np.repeat(clips, steps)
        sleeping = clips & (kinds == "sleep")
        stats["seconds"][str(int(count)//15)] = dict(
            clips=int(clips.sum()), mean=average(d[pick]), p95=p95(d[pick]), step=average(step[pick]),
            loop_end=average(ends[clips & (kinds == "loop")]), sleep_end=average(ends[sleeping]),
            sleep=average(d[np.repeat(sleeping, steps)]), jump20=average(step[pick] > 20.),
            valid=average(valid[pick]) if arm in H else None)
    return stats, errors


def paired(rows, left, right, mask=None, repeats=RESAMPLES):
    """Bootstrap whole scene clusters, keeping all three matched starting paths together."""
    totals = {}
    for row, a, b in zip(rows, left, right, strict=True):
        diff = a - b
        if mask is not None:
            diff = diff[row[mask]]
        if len(diff):
            key = row["cluster"]
            totals.setdefault(key, np.zeros(2))
            totals[key] += (diff.sum(), len(diff))
    if not totals:
        return None
    numer, denom = np.stack(list(totals.values())).T
    rng = np.random.default_rng(SEED)
    draw = rng.integers(len(totals), size=(repeats, len(totals)), dtype=np.int32)
    deltas = numer[draw].sum(1) / denom[draw].sum(1)
    return dict(delta=float(numer.sum()/denom.sum()), ci95=np.percentile(deltas, [2.5, 97.5]).tolist(),
                clusters=len(totals), steps=int(denom.sum()))


def compare(rows, errors, winner):
    pairs = [("H1", "G3"), ("H2", "H1"), ("H3", "H2"), ("H4", "H3"), ("H5i", "H4"),
             ("H5n", "H4"), ("H4", "G3"), ("H4", "Multi"), (winner, "G3"), (winner, "Multi")]
    report = {}
    for a, b in dict.fromkeys(pairs):
        value = paired(rows, errors[a], errors[b])
        value["exit"] = paired(rows, errors[a], errors[b], "exit")
        report[f"{a}-{b}"] = value
    return report


def interventions(rows, errors):
    results = {}
    for key in ("erase", "noread"):
        latencies = [r["n"]//2 if key == "erase" else 0 for r in rows]
        full = [d[i:] for d, i in zip(errors["H4"], latencies)]
        changed = [norm(r["xy"][key][i+1:] - r["truth"][i+1:]) for r, i in zip(rows, latencies)]
        dist = [norm(r["xy"][key][i+1:] - r["xy"]["H4"][i+1:]) for r, i in zip(rows, latencies)]
        result = paired(rows, changed, full)
        result.update(baseline=average(np.concatenate(full)), mean=average(np.concatenate(changed)),
                      displacement=average(np.concatenate(dist)), displacement95=p95(np.concatenate(dist)))
        results[key] = result
    return results


def gate_metrics(report, arm):
    """Every listed threshold is evaluated even when a model reports lost tracking."""
    reg, reglong = report["reg"][arm], report["reglong"][arm]
    test, long = report["test"][arm], report["long"][arm]
    durations = long["seconds"]
    return dict(
        reg_mean=reg["mean"] < 5., reg_median=reg["median"] < 3., reg_p95=reg["p95"] < 15.,
        reg_step=reg["step"] < 1., reg_direction=reg["angle45"] > .95, reg_loop=reg["loop_end"] < 5.,
        reg_still=reg["controls"]["A"]["step"] < .5,
        reg_fixed=reg["controls"]["C"]["mean"] <= report["g1_fixed"]+.5,
        reg_long=reglong["mean"] < 8., reg_hold=reg["hold"] < 5.,
        exit=test["exit"] < 6., exit_growth=test["exit_growth"] < 1.5,
        matched=test["matched"] < 3., far=test["far"] < 8.,
        erase=report["interventions"]["erase"]["delta"] < 1. if arm == "H4" else None,
        switch=(test["switch95"] is not None and test["switch95"] < 3.) if arm in RETRIEVAL else None,
        long60=durations["60"]["mean"] < 8., long120=durations["120"]["mean"] < 10.,
        long_loop=long["loop_end"] < 5., sleep120=durations["120"]["sleep_end"] < 3.,
        jump20=long["jump20"] < .001, valid=long["valid"] > .99 if arm in H else None)


def score(out):
    lock = json.loads((out / "locked.json").read_text(encoding="utf-8-sig"))
    winner = lock["winner"]
    if winner not in H:
        raise ValueError(f"Unrecognized locked arm {winner}")
    report = dict(winner=winner, contrasts={}, resamples=RESAMPLES, bootstrap_seed=SEED)
    for split in SPLITS:
        rows = read(out, split)
        errors, stats = {}, {}
        for arm in G + H:
            stats[arm], errors[arm] = summarize(rows, arm)
        report[split] = stats
        report["contrasts"][split] = compare(rows, errors, winner)
        if split == "test":
            report["interventions"] = interventions(rows, errors)
        if split == "reg":
            report["g1_fixed"] = control(rows, "G1", "C")["mean"]
        print(split, {arm: round(row["mean"], 3) for arm, row in stats.items()}, flush=True)
    report["passed"] = {arm: gate_metrics(report, arm) for arm in G + H}
    payload = json.dumps(report, indent=2, allow_nan=False)
    tmp = out / "results.part.json"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(out / "results.json")
    print("Locked", winner, report["passed"][winner])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    score(parser.parse_args().out)
