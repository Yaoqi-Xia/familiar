"""007-M5. Independent first-image references for the click and a desk-wide map.

All thresholds are fixed. The input chart is a search prior and a fallback.
Neither accepted measurements nor rejection decisions update any state.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from . import prepare_j, tracks_h as paths
else:
    import prepare_j, tracks_h as paths


ROOT = paths.ROOT / 'view_m5' / 'refs'
BASE = paths.ROOT / 'local_m' / 'base'
SPLITS = ('val', 'test', 'unseen', 'long', 'fresh')
EDGE = np.array([639., 359.])
GRID = np.stack(np.meshgrid([0., 319.5, 639.], [0., 179.5, 359.]), -1).reshape(-1, 2)
LK = dict(winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, .03),
          minEigThreshold=5.e-5)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def inside(x):
    return ((x >= 11.) & (x <= EDGE-11.)).all(-1)


def project(h, xy):
    return (xy @ h[:2, :2].T+h[:2, 2])/np.maximum(xy @ h[2, :2, None]+h[2, 2], .18)


def fixed_points(first):
    """One strongest Shi-Tomasi corner per 80 x 72 cell, at least 12 px from edges."""
    eigen = cv2.cornerMinEigenVal(first, 5)
    cells = eigen.reshape(5, 72, 8, 80).transpose(0, 2, 1, 3)
    peaks = cells[:, :, 12:-12, 12:-12].reshape(40, -1).argmax(1)
    i = np.arange(40)
    return np.column_stack((80*(i%8)+12+peaks%56, 72*(i//8)+12+peaks//56)).astype('f')


class Reference:
    def __init__(self, first, points):
        self.first = first.copy()
        self.points = np.array(points, dtype='f', copy=True)
        self.texture = np.array([inside(p) and cv2.meanStdDev(cv2.getRectSubPix(
            first, (21, 21), tuple(map(float, p))))[1][0, 0] >= 6. for p in self.points])

    def read(self, gray, chart):
        hint = project(chart, self.points)
        xy = hint.copy()
        good = np.zeros(len(xy), bool)
        ix = np.flatnonzero(self.texture & inside(hint))
        if len(ix):
            x = self.points[ix]
            y, flag, err = cv2.calcOpticalFlowPyrLK(
                self.first, gray, x, hint[ix].astype('f'), **LK)
            use = (flag[:, 0] > 0) & (err[:, 0] < 18.) & inside(y) & (norm(y-hint[ix]) < 9.)
            ix = ix[use]
            if len(ix):
                back, flag, err = cv2.calcOpticalFlowPyrLK(
                    gray, self.first, y[use], self.points[ix].copy(), **LK)
                keep = (flag[:, 0] > 0) & (err[:, 0] < 18.) & (norm(back-self.points[ix]) < 1.)
                good[ix[keep]] = True
                xy[ix[keep]] = y[use][keep]
        return xy, good


def fit(x, y, chart):
    """Fit absolute first-to-current geometry. Reject extrapolation across the viewport."""
    if len(x) < 10:
        return chart, False
    h, mask = cv2.findHomography(x, y, cv2.RANSAC, 2., maxIters=100, confidence=.995)
    if h is None or not np.isfinite(h).all():
        return chart, False
    keep = (mask[:, 0] > 0) & (norm(project(h, x)-y) < 2.)
    u = x[keep]
    if len(u) < max(10, .60*len(x)) or (np.ptp(u, axis=0) < [160, 100]).any():
        return chart, False
    if cv2.contourArea(cv2.convexHull(u)) < 16000.:
        return chart, False
    try:
        change = h @ np.linalg.inv(chart)
    except np.linalg.LinAlgError:
        return chart, False
    if (GRID @ change[2, :2]+change[2, 2] <= .18).any():
        return chart, False
    if norm(project(change, GRID)-GRID).max() >= 9.:
        return chart, False
    return h, True


class Single(Reference):
    def __init__(self, first, click):
        super().__init__(first, [click])

    def step(self, gray, chart):
        xy, good = self.read(gray, chart)
        return xy[0], bool(good[0])


class Multi(Reference):
    def __init__(self, first):
        super().__init__(first, fixed_points(first))

    def step(self, gray, chart):
        xy, good = self.read(gray, chart)
        return fit(self.points[good], xy[good], chart)


def sequence(frames, click, charts):
    """Batch the two independent LK queries over points, never over video time."""
    bank = Reference(frames[0], np.vstack([click, fixed_points(frames[0])]))
    n = len(charts)
    single, multi = np.empty((n, 2)), np.empty((n, 3, 3))
    s, m, support = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8)
    for t, (gray, h) in enumerate(zip(frames[1:], charts, strict=True)):
        xy, good = bank.read(gray, h)
        single[t], s[t] = xy[0], good[0]
        good[0] = False
        support[t] = good.sum()
        multi[t], m[t] = fit(bank.points[good], xy[good], h)
    if not np.isfinite(single).all() or not np.isfinite(multi).all():
        raise ValueError('Nonfinite first-view estimates')
    return dict(single=single, single_ok=s, multi=multi, multi_ok=m, support=support)


def process(item):
    if __package__:
        from .replay_m import gray_sequence
    else:
        from replay_m import gray_sequence
    cv2.setNumThreads(1)
    split, i = item
    with np.load(paths.path(BASE/split, i)) as z:
        chart, click, seed = z['chart'].astype(float), z['M0'][0], z['seed']
    rgb = prepare_j.source(split, i)
    frames = gray_sequence(rgb, len(chart)+1)
    pred = sequence(frames, click, chart)
    paths.save(paths.path(ROOT/split, i), seed=seed, **pred)
    return np.array([len(chart), pred['single_ok'].sum(), pred['multi_ok'].sum()], dtype=int)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    p.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    start = perf_counter()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print('Fixed protocol', sha, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in args.splits:
            total = np.zeros(3, dtype=int)
            count = prepare_j.COUNTS[split]
            for i, stats in enumerate(pool.map(process, [(split, j) for j in range(count)]), 1):
                total += stats
                if i%32 == 0 or i == count:
                    print(split, i, total.tolist(), round(perf_counter()-start, 1), 's', flush=True)
            steps, single, multi = total.tolist()
            report = dict(sha256=sha, clips=count, steps=steps, single_ok=single, multi_ok=multi)
            (ROOT/(split+'.json')).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
