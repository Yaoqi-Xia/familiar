"""007-M5 W. Remove both 9 px limits from the locked fixed-reference estimator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from . import refs_m5 as ref
else:
    import refs_m5 as ref


ROOT = ref.paths.ROOT / 'view_m5' / 'wide'


def fit(x, y, chart):
    """Mirror the locked fit. Only the final grid displacement check changes."""
    if len(x) < 10:
        return chart, False
    h, mask = cv2.findHomography(x, y, cv2.RANSAC, 2., maxIters=100, confidence=.995)
    if h is None or not np.isfinite(h).all():
        return chart, False
    keep = (mask[:, 0] > 0) & (ref.norm(ref.project(h, x)-y) < 2.)
    u = x[keep]
    if len(u) < max(10, .60*len(x)) or (np.ptp(u, axis=0) < [160, 100]).any():
        return chart, False
    if cv2.contourArea(cv2.convexHull(u)) < 16000.:
        return chart, False
    try:
        change = h @ np.linalg.inv(chart)
    except np.linalg.LinAlgError:
        return chart, False
    if (ref.GRID @ change[2, :2]+change[2, 2] <= .18).any():
        return chart, False
    grid = ref.project(change, ref.GRID)
    if not np.isfinite(grid).all() or (grid < -1280.).any() or (grid > 1920.).any():
        return chart, False
    return h, True


class Wide(ref.Multi):
    """Use the same 40 first-view corners and LK hints without a distance cutoff."""

    def read(self, gray, chart):
        hint = ref.project(chart, self.points)
        xy = hint.copy()
        good = np.zeros(len(xy), bool)
        ix = np.flatnonzero(self.texture & ref.inside(hint))
        if len(ix):
            x = self.points[ix]
            y, flag, err = cv2.calcOpticalFlowPyrLK(
                self.first, gray, x, hint[ix].astype('f'), **ref.LK)
            use = (flag[:, 0] > 0) & (err[:, 0] < 18.) & ref.inside(y)
            ix = ix[use]
            if len(ix):
                back, flag, err = cv2.calcOpticalFlowPyrLK(
                    gray, self.first, y[use], self.points[ix].copy(), **ref.LK)
                keep = (flag[:, 0] > 0) & (err[:, 0] < 18.) & (ref.norm(back-self.points[ix]) < 1.)
                good[ix[keep]] = True
                xy[ix[keep]] = y[use][keep]
        return xy, good

    def step(self, gray, chart):
        xy, good = self.read(gray, chart)
        return fit(self.points[good], xy[good], chart)


def process(item):
    if __package__:
        from .replay_m import gray_sequence
    else:
        from replay_m import gray_sequence
    cv2.setNumThreads(1)
    split, i = item
    with np.load(ref.paths.path(ref.BASE/split, i)) as z:
        chart, seed = z['chart'].astype(float), z['seed']
    frames = gray_sequence(ref.prepare_j.source(split, i), len(chart)+1)
    model = Wide(frames[0])
    wide = np.empty_like(chart)
    ok = np.zeros(len(chart), bool)
    for t, (gray, h) in enumerate(zip(frames[1:], chart, strict=True)):
        wide[t], ok[t] = model.step(gray, h)
    if not np.isfinite(wide).all() or not np.array_equal(wide[~ok], chart[~ok]):
        raise ValueError(f'Invalid wide map or fallback for {split} {i}')
    ref.paths.save(ref.paths.path(ROOT/split, i), seed=seed, wide=wide, wide_ok=ok)
    return len(chart), int(ok.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', nargs='+', choices=ref.SPLITS, default=ref.SPLITS)
    p.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    start = perf_counter()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    parent = hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest()
    print('Fixed W protocol', sha, 'using refs', parent, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in args.splits:
            steps = accepted = 0
            count = ref.prepare_j.COUNTS[split]
            for i, (n, ok) in enumerate(pool.map(process, [(split, j) for j in range(count)]), 1):
                steps += n
                accepted += ok
                if i%32 == 0 or i == count:
                    print(split, i, steps, accepted, round(perf_counter()-start, 1), 's', flush=True)
            report = dict(sha256=sha, refs_sha256=parent, clips=count, steps=steps, wide_ok=accepted)
            (ROOT/(split+'.json')).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
