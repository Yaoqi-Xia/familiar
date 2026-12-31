"""Matched static camera controls for F5. Build the trials without consulting any model."""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
DATA = ROOT / "data_f5"
OUT = ROOT / "anchor_20261227"
CM = np.array([5, 10, 15, 20, 30, 40])
PX = np.array([50, 100, 150])
LENGTH = np.array([10, 30, 70, 210])
DIRECTIONS = np.stack([np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4)], axis=1)
DIRECTIONS[np.abs(DIRECTIONS) < 1e-8] = 0.


def project(H, xy):
    v = xy @ H[:, :2].T + H[:, 2]
    return v[..., :2] / v[..., 2:]


def valid(safe, uv):
    x, y = np.moveaxis(np.rint(uv).astype(int), -1, 0)
    return ((x >= 0) & (x < 640) & (y >= 0) & (y < 360)
            & safe[y.clip(0, 359), x.clip(0, 639)])


def sites(H, safe):
    """Use the same nine starts for every heading. Select by relative image row and column."""
    y, x = np.where(safe[::4, ::4])
    origin = np.stack([x, y], axis=-1)*4
    candidates = project(np.linalg.inv(H), origin)
    mask = np.ones(len(candidates), dtype=bool)
    for direction in DIRECTIONS:
        uv = project(H, candidates[mask, None, :] + np.arange(1, 11)[:, None] * direction / 100)
        mask[mask] = valid(safe, uv).all(-1)
    pixels = origin[mask]
    rows, counts = np.unique(pixels[:, 1], return_counts=True)
    eligible = rows[counts >= 25]
    if len(eligible) < 3:
        raise RuntimeError("Desk has too few feasible grid rows")
    result = []
    for r in np.quantile(eligible, [.10, .50, .90], method="nearest"):
        xs = np.quantile(pixels[pixels[:, 1] == r, 0], [.10, .50, .90], method="nearest")
        result.extend([[x, r] for x in xs])
    return project(np.linalg.inv(H), np.array(result)), candidates


def pick(H, safe, ends, direction, pixels):
    """Hold destination and direction fixed. Accept all distances or none."""
    if not pixels:
        lengths = np.tile(CM[None], (len(ends), 1))
    else:
        # A straight line on the plane projects to a straight image line.
        uv = project(H, ends)
        ray = project(H, ends - .01 * direction) - uv
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        starts = project(np.linalg.inv(H), uv[:, None] + PX[None, :, None]*ray[:, None])
        lengths = ((ends[:, None] - starts) * direction).sum(-1)*100
    good = (lengths > 0).all(1) & (lengths[:, -1] <= 96)
    good &= valid(safe, project(H, ends - lengths[:, -1:] * direction/100))
    for idx in np.flatnonzero(good):
        distances = lengths[idx]
        # Each path shares the same last full steps. The fractional step is first.
        if not valid(safe, project(H, ends[idx] - distances[:, None]*direction/100)).all():
            continue
        ray = ends[idx] - np.arange(int(distances[-1])+1)[:, None]*direction/100
        if valid(safe, project(H, ray)).all():
            return ends[idx], distances
    return np.full(2, np.nan), np.full(lengths.shape[1], np.nan)


def scene(path):
    with np.load(path) as f:
        seed, rig, H, safe = int(f["seed"]), str(f["rig"]), f["H"], f["safe_mask"]
    grid, candidates = sites(H, safe)
    rng = np.random.default_rng([seed, 506])
    cm, px, sizes = [], [], []
    for direction in DIRECTIONS:
        endpoints = candidates[rng.permutation(len(candidates))]
        end, _ = pick(H, safe, endpoints, direction, False)
        cm.append(end)
        end, lengths = pick(H, safe, endpoints, direction, True)
        px.append(end)
        sizes.append(lengths)
    return dict(seed=seed, rig=rig, grid=grid, cm=cm, px=px, sizes=sizes, H=H)


def sequence(cases, which):
    """Return source scene ids, initial image clicks, commands and after-step labels."""
    n = len(cases["H"])
    dirs = np.broadcast_to(DIRECTIONS, (n, 8, 2))
    if which == "grid":
        start = np.broadcast_to(cases["grid"][:, None], (n, 8, 9, 2))
        act = np.broadcast_to(dirs[:, :, None, None], (n, 8, 9, 10, 2))
    elif which in ("dist", "pixels"):
        if which == "dist":
            sizes = np.broadcast_to(CM, (n, 8, len(CM)))
            end, total = cases["cm"], 40
        else:
            sizes, end, total = cases["sizes"], cases["px"], 96
        start = end[:, :, None] - sizes[..., None]*dirs[:, :, None]/100
        amplitudes = np.clip(sizes[..., None] - np.arange(total)[::-1], 0., 1.)
        act = dirs[:, :, None, None] * amplitudes[..., None]
    elif which == "path":
        # The same elapsed time, same last ten commands, extra 20 cm excursions.
        start = np.broadcast_to(cases["grid"][:, None, None, 4], (n, 8, 4, 2))
        act = np.zeros((n, 8, 4, 210, 2))
        side = np.roll(dirs, -2, axis=1)
        for i, length in enumerate(LENGTH):
            t = np.arange(length-10)
            act[:, :, i, 210-length:200] = side[:, :, None] * np.where(t//10 % 2, -1, 1)[:, None]
        act[..., 200:, :] = dirs[:, :, None, None]
    elif which == "reset":
        start = cases["cm"] - .40 * dirs
        act = dirs[:, :, None] * np.repeat([1, -1, 1, -1], 40)[:, None]
    else:
        raise ValueError(which)
    shape = start.shape[:-1]
    ids = np.repeat(np.arange(n), np.prod(shape[1:]))
    start = start.reshape(-1, 2)
    act = act.reshape(len(ids), -1, 2)
    first = np.zeros((len(ids), 1, 2))
    xyz = start[:, None] + np.concatenate([first, act.cumsum(1)/100], 1)
    H = cases["H"][ids]
    raw = xyz @ H[:, :, :2].transpose(0, 2, 1) + H[:, None, :, 2]
    uv = raw[..., :2] / raw[..., 2:]
    return shape, ids, uv[:, 0].astype("f"), act.astype("f"), uv[:, 1:].astype("f")


def generate(data, out):
    records = []
    for i in range(192):
        row = scene(data / f"scene_{i:04d}.npz")
        records.append(row)
        if len(records) % 32 == 0:
            print("Prepared", len(records))
    cases = {k: np.array([r[k] for r in records]) for k in records[0]}
    for k in ("cm", "px"):
        print(k, "missing scene-heading groups", np.isnan(cases[k][..., 0]).sum())
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "cases.npz", **cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    generate(args.data, args.out)
