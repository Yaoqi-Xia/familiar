"""007-J paired evaluation. All post-click steps count, including rejected estimates."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_h as h, tracks_h as paths
else:
    import score_h as h, tracks_h as paths


OUT = paths.ROOT / "composite_j"
SPLITS = ("test", "unseen", "long", "reg", "reglong", "fresh")
COUNTS = {**paths.COUNTS, "fresh": 128}
ARMS = ("H3", "A", "B", "C", "D")


def labels(split, i, source):
    """Adapt a single trajectory to the original H metric definitions."""
    reg = split in ("reg", "reglong")
    xy = source["xy"].astype(float)
    truth = xy[3] if reg else xy
    anchor = xy[1] if reg else source["anchor"]
    kind = str(source["special" if reg else "kind"])
    pair = -1 if reg else int(source["pair"])
    n, commands = len(truth) - 1, source["actions"]
    if (n <= 0 or truth.shape != (n+1, 2) or anchor.shape != truth.shape
            or commands.shape != (n, 2) or int(source["fps"]) != 15
            or not all(np.isfinite(a).all() for a in (truth, anchor, commands))):
        raise ValueError("Invalid trajectory labels")
    if split == "fresh" and int(source["seed"]) != 898000 + i:
        raise ValueError("Unexpected independent sequence seed")
    outside = np.any((anchor[1:] < 0.) | (anchor[1:] > [639., 359.]), axis=1)
    sides = np.zeros(n, int)
    if outside.any():
        start = np.flatnonzero(outside)[0]
        back = np.flatnonzero(~outside[start:])
        width = min(12, start, back[0] if len(back) else n-start)
        sides[start-width:start] = -1
        sides[start:start+width] = 1
    hold = np.zeros(n, bool)
    active = np.flatnonzero(h.norm(commands) > 1e-6)
    if kind == "hold" and active.size:
        hold[active[-1]+1:] = True
    return dict(truth=truth, n=n, kind=kind, cluster=pair if pair >= 0 else -1-i, exit=outside,
                sides=sides, hold=hold, far=h.norm(truth[1:]-anchor[1:]) >= 150.,
                cases=xy[:3] if reg else None)


def prediction(row, pred, archived=False):
    """Use H3 as the schema key for each separate H3-derived model so H scoring is unchanged."""
    def points(suffix, target):
        name = ("H3" if archived else "xy") + suffix
        p = pred[name].astype(float)
        if not archived:
            if p.shape != target[1:].shape:
                raise ValueError(f"{name} must contain only post-click coordinates")
            p = np.concatenate((target[:1], p))
        h.checks(p, target, name)
        return p

    xy = points("", row["truth"])
    conf = pred["H3_conf"][1:] if archived else pred["conf"]
    valid = pred["H3_valid"][1:] if archived else pred["valid"]
    if (conf.shape != (row["n"],) or valid.shape != conf.shape
            or not np.isin(valid, (0, 1)).all() or not ((conf >= 0.) & (conf <= 1.)).all()):
        raise ValueError("Invalid prediction confidence or validity")
    controls = {}
    if row["cases"] is not None:
        fields = [("H3_" if archived else "xy_")+k in pred for k in "ABC"]
        if any(fields) and not all(fields):
            raise ValueError("Incomplete G controls")
        if all(fields):
            controls["H3"] = {k: points("_"+k, t)-t for k, t in zip("ABC", row["cases"], strict=True)}
    return dict(row, xy={"H3": xy}, confidence={"H3": conf.astype(float)},
                valid={"H3": valid.astype(bool)}, controls=controls)


def summarize(rows):
    if len({bool(r["controls"]) for r in rows}) != 1:
        raise ValueError("Inconsistent availability of G controls")
    stats, errors = h.summarize(rows, "H3")
    invalid = ~np.concatenate([r["valid"]["H3"] for r in rows])
    stats.update(invalid=float(invalid.mean()), invalid_n=int(invalid.sum()),
                 over20=float((np.concatenate(errors) > 20.).mean()),
                 matched_miss=h.average([e[-1] for r, e in zip(rows, errors, strict=True)
                                         if r["cluster"] >= 0]))
    return stats, errors


def spreads(rows):
    """One value per camera path, after validating complete triples in h.summarize."""
    triples = {}
    for r in rows:
        if r["cluster"] >= 0:
            triples.setdefault(r["cluster"], []).append(r["xy"]["H3"][-1])
    return [h.norm(points-np.roll(points, 1, axis=0)).mean() for points in triples.values()]


def contrast(rows, left, right):
    """Left minus right in pixels. A positive reduction_pct favors left."""
    result = h.paired(rows, left, right)
    baseline = np.concatenate(right).mean()
    result["reduction_pct"] = float(-100. * result["delta"] / baseline) if baseline else None
    result["exit"] = h.paired(rows, left, right, "exit")
    for key, kind in (("loop_end", "loop"), ("sleep120", "sleep")):
        take = [i for i, r in enumerate(rows)
                if r["kind"] == kind and (kind != "sleep" or r["n"] == 1800)]
        if take:
            result[key] = h.paired([rows[i] for i in take], [left[i][-1:] for i in take],
                                   [right[i][-1:] for i in take])
    return result


def measures(split, arms, eval_dir, h3_seed, fresh_dir):
    base = paths.OUT / ("pred" if h3_seed == 70801 else f"rep_{h3_seed}") / split
    archived = "H3" in arms and split in h.SPLITS and not (eval_dir/"H3"/split).exists()
    folder = {a: base if archived and a == "H3" else eval_dir/a/split for a in arms}
    rows, by_arm = [], {arm: [] for arm in arms}
    for i in range(COUNTS[split]):
        file = paths.path(fresh_dir, i) if split == "fresh" else paths.source(split, i)
        with np.load(file) as f:
            row = labels(split, i, f)
        rows.append(row)
        for arm in arms:
            file = paths.path(folder[arm], i)
            try:
                with np.load(file) as f:
                    by_arm[arm].append(prediction(row, f, archived and arm == "H3"))
            except Exception as exc:
                raise ValueError(f"Cannot score {file}") from exc
    stats, errors, groups = {}, {}, {}
    for arm in arms:
        stats[arm], errors[arm] = summarize(by_arm[arm])
        groups[arm] = np.asarray(spreads(by_arm[arm]))[:, None]
    contrasts = {}
    for right, left in itertools.combinations(arms, 2):
        pair = contrast(rows, errors[left], errors[right])
        pair["p95_delta"] = stats[left]["p95"] - stats[right]["p95"]
        pair["invalid_delta"] = stats[left]["invalid"] - stats[right]["invalid"]
        if len(groups[left]):
            ids = [dict(cluster=i) for i in range(len(groups[left]))]
            pair["matched"] = h.paired(ids, groups[left], groups[right])
        contrasts[f"{left}-{right}"] = pair
    return stats, contrasts, archived


def gates(report, arm):
    """Evaluate predefined numeric checks only. Feedback tests and speed are reported separately."""
    test = report["test"][arm]
    long = report["long"][arm]
    sleep = long["seconds"]["120"]["sleep_end"]
    stage = dict(mean=test["mean"] <= 10., p95=test["p95"] <= 35., exit=test["exit"] <= 25.,
                 matched=test["matched"] <= 7., loop_end=long["loop_end"] <= 7., sleep120=sleep <= 8.)
    anchoring = dict(exit=test["exit"] < 6., matched=test["matched"] < 3.,
                     loop_end=long["loop_end"] < 5., sleep120=sleep < 3.)
    result = dict(stage=stage, anchoring=anchoring)
    clean = report["contrasts"]["test"].get(arm+"-A")
    if clean is not None:
        result["vs_clean"] = dict(gain10=clean["reduction_pct"] is not None and clean["reduction_pct"] >= 10.,
                                  ci_below_zero=clean["ci95"][1] < 0.,
                                  p95_change_px=clean["p95_delta"],
                                  sleep_change_px=sleep-report["long"]["A"]["seconds"]["120"]["sleep_end"])
    if "reg" in report and "reglong" in report and report["reg"][arm].get("controls"):
        rows = {k: {"H3": report[k][arm]} for k in ("test", "long", "reg", "reglong")}
        result["original_h"] = h.gate_metrics(dict(rows, g1_fixed=report["g1_fixed"]), "H3")
    return result


def score(eval_dir=OUT/"eval", arms=ARMS, splits=SPLITS, h3_seed=70801, fresh_dir=OUT/"data"/"fresh"):
    """Read complete splits. Fall back to archived H3 only for a wholly absent baseline directory."""
    if not arms or len(set(arms)) != len(arms) or not splits or len(set(splits)) != len(splits):
        raise ValueError("Supply unique arms and splits")
    # Report C-A and D-C even if inference ran the primary arms first.
    arms = [a for a in ARMS if a in arms] + [a for a in arms if a not in ARMS]
    report = dict(arms=list(arms), contrasts={}, resamples=h.RESAMPLES, bootstrap_seed=h.SEED,
                  archived_h3=[], h3_seed=h3_seed)
    for split in splits:
        stats, contrasts, archived = measures(split, arms, Path(eval_dir), h3_seed, Path(fresh_dir))
        if archived:
            report["archived_h3"].append(split)
        report[split], report["contrasts"][split] = stats, contrasts
        print(split, {a: round(m["mean"], 4) for a, m in stats.items()}, flush=True)
    if "reg" in report:
        report["g1_fixed"] = json.loads((h.OUT/"results.json").read_text(encoding="utf-8"))["g1_fixed"]
    if "test" in report and "long" in report:
        report["checks"] = {a: gates(report, a) for a in arms}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, default=OUT/"eval")
    p.add_argument("--output", type=Path)
    p.add_argument("--fresh-dir", type=Path, default=OUT/"data"/"fresh")
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=COUNTS)
    p.add_argument("--h3-seed", type=int, default=70801)
    args = p.parse_args()
    result = score(args.eval_dir, args.arms, args.splits, args.h3_seed, args.fresh_dir)
    output = args.output or args.eval_dir/"scores.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".part.json")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
