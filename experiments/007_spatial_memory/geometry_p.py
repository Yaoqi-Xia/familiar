"""007P-F. Cache frozen, continuous MoGe-2 Small features once per clean RGB.

Only the image and M6-D's estimate H enter the extractor. The local fit sets
the origin and scale. No obstacle threshold, guard grid or simulator labels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from runtime.geometry import Geometry
from runtime.spatial_map import _plane


ROOT = Path(__file__).resolve().parents[2] / 'runs/007_spatial_memory/world_p'
SPLITS = ('train', 'val', 'test')
BUDGET = 2_400_000_000


def channels(obs, chart):
    """Quantize signed height [-2L, 2L], tilt [0, 90 deg], reliability and validity.

    Reliability is the valid fraction in a 5x5 window discounted by local
    height variation. It is a smooth proxy, not a calibrated probability.
    """
    depth, k = obs.depth, obs.K
    out = np.zeros((*depth.shape, 4), dtype=np.uint8)
    try:
        plane, unit = _plane(depth, k, chart.astype(float), False)
    except (ValueError, np.linalg.LinAlgError):
        return out
    n = plane[:3].astype('f')
    u = (np.arange(depth.shape[1], dtype='f') - k[0, 2]) / k[0, 0]
    v = (np.arange(depth.shape[0], dtype='f') - k[1, 2]) / k[1, 1]
    rays = n[0]*u + n[1]*v[:, None] + n[2]
    normals = obs.normal
    norm = np.sqrt(np.einsum('ijk,ijk->ij', normals, normals))
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(norm) & (norm > 1.e-6)
    distance = np.where(valid, depth, 0.) * rays + np.float32(plane[3])
    height = np.where(valid, distance / unit, 0.).astype('f')
    cosine = np.abs(np.einsum('ijk,k->ij', normals, n)) / np.maximum(norm, 1.e-6)
    slope = np.arccos(np.clip(np.where(valid, cosine, 1.), 0., 1.)) * (2./np.pi)
    support = cv2.blur(valid.astype('f'), (5, 5))
    weight = np.maximum(support, 1.e-6)
    mean = cv2.blur(height, (5, 5)) / weight
    variance = cv2.blur(height*height, (5, 5)) / weight - mean*mean
    confidence = support / (1. + np.sqrt(np.maximum(variance, 0.))/.10)
    for i, val in enumerate((.5 + .25*height, slope, confidence)):
        out[..., i] = np.rint(255.*np.clip(val, 0., 1.)).astype('uint8')
    out[..., 3] = valid
    out[~valid] = 0
    return out


def process(engine, pool, path, dest, remaining=BUDGET):
    with np.load(path, allow_pickle=False) as source:
        rgb, chart = source['rgb'], source['H']
    if rgb.shape[1:] != (360, 640, 3) or chart.shape != (len(rgb), 3, 3):
        raise ValueError(f'invalid RGB or tracker chart at {path}')
    if dest.exists():
        features = np.load(dest, mmap_mode='r')
        if features.shape != (*rgb.shape[:3], 4) or features.dtype != np.uint8:
            raise ValueError(f'invalid cache at {dest}')
    else:
        if len(rgb)*360*640*4+256 > remaining:
            raise RuntimeError('MoGe feature cache capped at 2.4 GB')
        work = [pool.submit(channels, engine.infer(image), h) for image, h in zip(rgb, chart)]
        features = np.stack([job.result() for job in work])
        tmp = dest.with_suffix('.npy.part')
        with tmp.open('wb') as file:
            np.save(file, features, allow_pickle=False)
        tmp.replace(dest)
    return features[..., 3].mean(axis=(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', nargs='+', choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = perf_counter()
    remaining = BUDGET-sum(p.stat().st_size for p in (ROOT/'geo').glob('*/*.npy'))
    engine = Geometry()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for split in args.split:
                folder = ROOT / 'geo' / split
                folder.mkdir(parents=True, exist_ok=True)
                valid = []
                paths = sorted((ROOT / 'data' / split).glob('[0-9][0-9][0-9][0-9].npz'))
                for i, path in enumerate(paths, 1):
                    dest = folder / (path.stem + '.npy')
                    new = not dest.exists()
                    valid.extend(process(engine, pool, path, dest, remaining))
                    if new:
                        remaining -= dest.stat().st_size
                    if i == 1 or i % 64 == 0 or i == len(paths):
                        print(split, i, 'frames', len(valid), 'failed', valid.count(0.),
                              'valid %', round(100*np.mean(valid), 2),
                              'peak MiB', round(engine.peak, 1),
                              'elapsed', round(perf_counter()-start, 1), flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
