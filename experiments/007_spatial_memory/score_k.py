"""Score the four locked clean-RGB 007-K branches against the archived H3 reference."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_h as h, score_j as j, tracks_h as paths
else:
    import score_h as h, score_j as j, tracks_h as paths


OUT = paths.ROOT / "projection_k"
ARMS = ("A", "B", "C", "D")
TOLERANCE = .005


def prediction(row, stream, arm):
    """Adapt click-inclusive predictions. Only the actual joint-motion case is run for G."""
    fields = {"H3"+s: stream[arm+s] for s in ("", "_conf", "_valid")}
    for key in ("H3_conf", "H3_valid"):
        if fields[key].shape != (row["n"]+1,):
            raise ValueError(f"Expected click-inclusive {key} for {arm}")
    return j.prediction(row, fields, archived=True)


def reference(split, i, row):
    if split == "fresh":
        with np.load(paths.path(j.OUT / "eval" / "H3" / split, i)) as saved:
            return j.prediction(row, saved)
    with np.load(paths.path(h.OUT / "pred" / split, i)) as saved:
        return prediction(row, saved, "H3")


def reproduce(rows, expected):
    """The comparison is coordinate-wise, before averaging, and excludes the known click."""
    def stack(items, field):
        return np.concatenate([r[field]["H3"][int(field == "xy"):] for r in items])

    diff = stack(rows, "xy") - stack(expected, "xy")
    worst = float(np.abs(diff).max())
    return dict(steps=len(diff), max_component=worst, mean_distance=float(h.norm(diff).mean()),
                changed_valid=int(np.sum(stack(rows, "valid") != stack(expected, "valid"))),
                max_confidence=float(np.abs(stack(rows, "confidence")-stack(expected, "confidence")).max()),
                tolerance=TOLERANCE, within_tolerance=worst < TOLERANCE)


def p95_draws(rows, errors, repeats=h.RESAMPLES):
    """Rebuild pooled linear quantiles with one shared multiplicity per camera in each draw."""
    ids = {}
    group = np.concatenate([np.full(r["n"], ids.setdefault(r["cluster"], len(ids)), np.int32)
                            for r in rows])
    rng = np.random.default_rng(h.SEED)
    draws = rng.integers(len(ids), size=(repeats, len(ids)), dtype=np.int32)
    ordered = {}
    for arm, parts in errors.items():
        values = np.concatenate(parts)
        index = np.argsort(values)
        ordered[arm] = values[index], group[index]
    result = {a: np.empty(repeats) for a in errors}
    # Rank counts avoid sorting the same trajectories 10,000 times. Bound temporary RAM.
    for start in range(0, repeats, 64):
        sample = draws[start:start+64]
        weights = np.zeros_like(sample)
        np.add.at(weights, (np.arange(len(sample))[:, None], sample), 1)
        for arm, (values, keys) in ordered.items():
            cdf = np.cumsum(weights[:, keys], axis=1, dtype=np.int32)
            rank = .95 * (cdf[:, -1] - 1)
            low = np.sum(cdf <= np.floor(rank).astype(np.int32)[:, None], axis=1)
            high = np.sum(cdf <= np.ceil(rank).astype(np.int32)[:, None], axis=1)
            result[arm][start:start+len(sample)] = values[low] + (values[high]-values[low]) * (rank % 1)
    return result


def compare(rows, by_arm, primary=False):
    stats, errors, spreads = {}, {}, {}
    inside = [dict(cluster=r["cluster"], origin_in=~r["exit"]) for r in rows]
    for arm, items in by_arm.items():
        stats[arm], errors[arm] = j.summarize(items)
        mask = np.concatenate([r["origin_in"] for r in inside])
        stats[arm]["origin_in"] = h.average(np.concatenate(errors[arm])[mask])
        stats[arm]["origin_in_n"] = int(mask.sum())
        spreads[arm] = np.asarray(j.spreads(items))[:, None]
    quantiles = p95_draws(rows, errors) if primary else None
    contrasts = {}
    for right, left in itertools.combinations(by_arm, 2):
        pair = j.contrast(rows, errors[left], errors[right])
        pair["origin_in"] = h.paired(inside, errors[left], errors[right], "origin_in")
        pair["invalid_delta"] = stats[left]["invalid"] - stats[right]["invalid"]
        pair["p95_delta"] = stats[left]["p95"] - stats[right]["p95"]
        if primary:
            diff = quantiles[left] - quantiles[right]
            pair["p95"] = dict(delta=pair["p95_delta"], ci95=np.percentile(diff, [2.5, 97.5]).tolist(),
                               clusters=pair["clusters"], steps=pair["steps"])
        if len(spreads[left]):
            ids = [dict(cluster=i) for i in range(len(spreads[left]))]
            pair["matched"] = h.paired(ids, spreads[left], spreads[right])
        contrasts[f"{left}-{right}"] = pair
    return stats, contrasts


def measures(folder, split):
    rows, expected = [], []
    items = {a: [] for a in ARMS}
    for i in range(j.COUNTS[split]):
        src = (paths.path(j.OUT/"data"/"fresh", i) if split == "fresh" else paths.source(split, i))
        with np.load(src) as data:
            row = j.labels(split, i, data)
        rows.append(row)
        expected.append(reference(split, i, row))
        file = paths.path(folder / split, i)
        with np.load(file) as stream:
            for arm in ARMS:
                try:
                    items[arm].append(prediction(row, stream, arm))
                except Exception as exc:
                    raise ValueError(f"Invalid arm {arm} in {file}") from exc
    check = reproduce(items["A"], expected)
    stats, contrasts = compare(rows, items, primary=split == "test")
    return stats, contrasts, check


def score(folder=OUT/"pred", skip_fresh=False):
    splits = h.SPLITS if skip_fresh else j.SPLITS
    report = dict(arms=list(ARMS), contrasts={}, h3_replay={}, resamples=h.RESAMPLES,
                  bootstrap_seed=h.SEED, regression_case="joint motion only",
                  pairing="Left minus right. Paired camera bootstrap, matched triples intact.")
    for split in splits:
        stats, contrasts, check = measures(folder, split)
        report[split] = stats
        report["contrasts"][split] = contrasts
        report["h3_replay"][split] = check
        print(split, {a: round(m["mean"], 4) for a, m in stats.items()},
              "H3 max component", check["max_component"], flush=True)
    report["checks"] = {}
    for arm in ARMS:
        checks = j.gates(report, arm)
        if "vs_clean" in checks:
            checks["vs_h3"] = checks.pop("vs_clean")
        report["checks"][arm] = checks
    report["h3_core_reproduced"] = all(report["h3_replay"][s]["within_tolerance"] for s in h.SPLITS)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT/"pred")
    parser.add_argument("--output", type=Path, default=OUT/"scores.json")
    parser.add_argument("--skip-fresh", action="store_true")
    args = parser.parse_args()
    result = score(args.folder, args.skip_fresh)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".part.json")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(args.output)
    print("H3 core replay", result["h3_core_reproduced"])
    print("Spatial targets met", {a: sum(c["stage"].values()) for a, c in result["checks"].items()})
