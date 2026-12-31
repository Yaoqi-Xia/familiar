"""K3. Compare a direct first-view read to frozen 007-H charts on stationary contacts."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import tracks_h as tracks
else:
    import tracks_h as tracks


OUT = tracks.ROOT / "projection_k" / "stationary"
ARMS = ("H3", "H4", "short", "long", "direct")
REASONS = ("accept", "forward", "round_trip", "coverage", "fit")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def apply(h, xy):
    """Project one or many 2D points by the matching causal transforms."""
    q = (h[..., :2, :2] @ xy[..., None])[..., 0] + h[..., :2, 2]
    z = (h[..., 2, :2] * xy).sum(axis=-1, keepdims=True) + h[..., 2, 2:]
    return q / np.maximum(z, .18)


def direct_read(first, now, corners, click):
    """Try to relocalize the click using only the original view and the current frame."""
    _, ok, seen = tracks.match(first, now, corners)
    if ok.sum() < 10:
        return None, 1
    x, y = corners[ok], seen[ok]
    _, back, returned = tracks.match(now, first, y)
    valid = back & (norm(returned - x) < 1.5)
    if valid.sum() < 10:
        return None, 2
    x, y = x[valid], y[valid]
    if (np.ptp(x, axis=0).min() <= 108
            or cv2.pointPolygonTest(cv2.convexHull(x), tuple(map(float, click)), False) < 0):
        return None, 3
    fit = tracks.fit(x, y)
    if fit is None or (norm(apply(fit, x) - y) < 3.).sum() < 10:
        return None, 4
    return apply(fit, click), 0


def stationary(rgb, click, delta):
    """Zero-motion diagnostic only. Preserve any last accepted correction during fallback."""
    if len(rgb) != len(delta) + 1:
        raise ValueError("Require one adjacent-frame estimate for each new image")
    first = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY)
    corners = tracks.corners(first)
    state = np.array(click, dtype=float)
    chosen, predicted, reasons = [], [], []
    for frame, h in zip(rgb[1:], delta):
        now = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        trial = apply(h, state)
        read, reason = direct_read(first, now, corners, click)
        state = trial if read is None else read
        predicted.append(trial)
        chosen.append(state)
        reasons.append(reason)
    return dict(direct=np.array(chosen), pre_direct=np.array(predicted), reason=np.array(reasons))


def recover(i):
    path = tracks.source("long", i)
    with np.load(path) as data:
        if str(data["kind"]) != "sleep" or np.any(data["actions"] != 0):
            raise ValueError(f"{path} is not a zero-command sleep sequence")
        rgb, click = data["rgb"], data["xy"][0].astype(float)
    with np.load(tracks.path(tracks.OUT / "tracks" / "long", i)) as cache:
        short, long, delta = (cache[key].astype(float) for key in ("short", "long", "delta"))
        age = cache["info"][:, 2].astype(int)
    r = stationary(rgb, click, delta)
    # Pre-update H4 is its previous accepted chart advanced by the local frame estimate.
    prior = np.concatenate([np.eye(3)[None], long[:-1]])
    h = delta @ prior
    h = np.where(h[:, 2:, 2:] > .1, h / np.maximum(h[:, 2:, 2:], .1), np.eye(3))
    r.update(short=apply(short, click), long=apply(long, click), pre_long=apply(h, click), age=age)
    np.testing.assert_allclose(r["pre_long"][age == 0], r["long"][age == 0], atol=.002, rtol=0)
    with np.load(tracks.path(tracks.OUT / "pred" / "long", i)) as pred:
        for arm in ("H3", "H4"):
            np.testing.assert_allclose(pred[arm][0], click, atol=.005, rtol=0)
            r[arm] = pred[arm][1:].astype(float)
    return r


def scored(i, r):
    with np.load(tracks.source("long", i)) as data:
        xy = data["xy"].astype(float)
        surface = str(data["surface"])
    if any(r[arm].shape != xy[1:].shape or not np.isfinite(r[arm]).all() for arm in ARMS):
        raise ValueError(f"Invalid output shape or value for long sequence {i}")
    n = len(xy) - 1
    # Step error omits initial displacement of the user click, which is exact.
    d = {arm: r[arm] - xy[1:] for arm in (*ARMS, "pre_long", "pre_direct")}
    e = {arm: norm(v) for arm, v in d.items()}
    step = {arm: norm(np.diff(d[arm], axis=0, prepend=np.zeros((1, 2)))) for arm in ARMS}
    t = np.arange(1, n+1)
    flags = dict(first=r["age"] == t, revisit=(r["age"] >= 24) & (r["age"] < t),
                 recent=(r["age"] > 0) & (r["age"] < 24) & (r["age"] < t),
                 direct=r["reason"] == 0, near=norm(xy[1:] - xy[0]) <= 5.)
    return dict(i=i, surface=surface, n=n, e=e, step=step, flags=flags, reason=r["reason"])


def avg(x):
    return float(np.mean(x)) if len(x) else None


def updates(before, after, mask):
    """Measure the immediate registration change at each accepted update."""
    a, b = before[mask], after[mask]
    return dict(count=len(a), pre=avg(a), post=avg(b), gain=avg(a-b),
                improved=int(np.sum(a-b > .1)), worse=int(np.sum(b-a > .1)),
                within5=int(np.sum(b < 5.)), above10=int(np.sum(b > 10.)))


def aggregate(rows):
    errors = {a: np.concatenate([r["e"][a] for r in rows]) for a in rows[0]["e"]}
    flags = {k: np.concatenate([r["flags"][k] for r in rows]) for k in rows[0]["flags"]}
    reason = np.concatenate([r["reason"] for r in rows])
    report = dict(clips=len(rows), steps=len(reason), near=int(flags["near"].sum()),
                  reasons={name: int(np.sum(reason == code)) for code, name in enumerate(REASONS)},
                  h4_attempts=sum(r["n"] // 3 for r in rows),
                  direct_accept_ends=sum(int(r["reason"][-1] == 0) for r in rows))
    report["updates"] = {k: updates(errors["pre_long"], errors["long"], flags[k])
                         for k in ("first", "revisit", "recent")}
    report["updates"]["direct"] = updates(errors["pre_direct"], errors["direct"], flags["direct"])
    report["arms"] = {}
    for a in ARMS:
        e = errors[a]
        step = np.concatenate([r["step"][a] for r in rows])
        report["arms"][a] = dict(mean=avg(e), p95=float(np.percentile(e, 95)),
                                  step=avg(step), jumps20=int(np.sum(step > 20.)),
                                  worst=float(e.max()), outside5=avg(e[~flags["near"]]),
                                  near5=avg(e[flags["near"]]),
                                  end=avg([r["e"][a][-1] for r in rows]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = []
    for i in range(tracks.COUNTS["long"]):
        with np.load(tracks.source("long", i)) as data:
            if str(data["kind"]) != "sleep":
                continue
        file = tracks.path(args.out, i)
        if not args.score_only:
            tracks.save(file, **recover(i))
        with np.load(file) as records:
            row = scored(i, dict(records))
        rows.append(row)
        print("K3", i, row["surface"], row["n"], "direct reads", int(row["flags"]["direct"].sum()),
              flush=True)
    by_duration = {str(sec): aggregate([r for r in rows if r["n"] == 15*sec]) for sec in (30, 60, 120)}
    if any(v["clips"] != 6 for v in by_duration.values()) or len(rows) != 18:
        raise ValueError("Incomplete H sleep archive")
    report = dict(all=aggregate(rows), seconds=by_duration,
                  clips={str(r["i"]): dict(surface=r["surface"], **aggregate([r])) for r in rows})
    (args.out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()
