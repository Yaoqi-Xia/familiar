"""007-L P3. Infer a desk plane from one RGB image and frozen MoGe-2 Small."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

if __package__:
    from . import prepare_j
else:
    import prepare_j


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs' / '007_spatial_memory' / 'perspective_l' / 'moge'
WEIGHTS = ROOT / 'models/moge-2-vits-normal/model.pt'
DIGEST = '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'
SPLITS = ('val', 'test', 'unseen', 'long', 'fresh')


def first(path):
    """Decode only the first RGB array slice, even for compressed long clips."""
    with zipfile.ZipFile(path) as z, z.open('rgb.npy') as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(path)
        shape, order, kind = np.lib.format.read_array_header_1_0(f)
        if order or kind != np.uint8 or shape[1:] != (360, 640, 3):
            raise ValueError(path)
        return np.frombuffer(f.read(360*640*3), np.uint8).reshape(360, 640, 3).copy()


def intrinsics(normalized, shape):
    """MoGe maps pixel centers into [0, 1]. H uses zero for the first center."""
    height, width = shape[:2]
    matrix = np.asarray(normalized, dtype=float).copy()
    matrix[:2] *= np.array([[width], [height]])
    matrix[:2, 2] -= .5
    return matrix


def plane(xyz):
    """Deterministic dominant-plane fit in camera space, independent of world scale."""
    h, w = xyz.shape[:2]
    x, y = np.meshgrid(np.linspace(.06, .94, 48), np.linspace(.11, .89, 28))
    pts = xyz[(y*h).astype(int), (x*w).astype(int)].astype(float)
    valid = np.isfinite(pts).all(-1) & (pts[..., 2] > 0)
    p = pts[valid]
    reject = dict(normal=np.array([0., 0., 1.]), support=0., rmse=1., ok=False)
    if len(p) < 100:
        return reject
    p /= np.median(p[:, 2])
    # A single table dominates the view. Use a bounded consensus score so
    # that books, mugs or walls cannot dominate the residual by their distance.
    a, b, c = p[np.random.default_rng(7103).integers(len(p), size=(3, 128))]
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-4
    if not np.any(good):
        return reject
    normals = normals[good] / lengths[good, None]
    offsets = np.sum(normals * a[good], axis=1)
    band = .015
    residual = (p @ normals.T - offsets) / band
    cost = np.minimum(1., residual**2).sum(axis=0)
    i = np.argmin(cost)
    n, d = normals[i], offsets[i]
    for _ in range(4):
        err = p @ n - d
        weight = np.maximum(0., 1. - (err / band)**2)**2
        if weight.sum() < 12:
            return reject
        center = np.average(p, axis=0, weights=weight)
        centered = p - center
        cov = (centered * weight[:, None]).T @ centered
        eigen, vectors = np.linalg.eigh(cov)
        if eigen[1] < 1.e-6:
            return reject
        n = vectors[:, 0]
        d = n @ center
    err = p @ n - d
    inlier = np.abs(err) <= band
    if inlier.sum() < 12:
        return reject
    support = inlier.sum() / valid.size
    spans = np.ptp(np.column_stack([x[valid], y[valid]])[inlier], axis=0)
    if n[2] < 0:
        n *= -1
    return dict(normal=n, support=support, rmse=float(np.sqrt(np.mean(err[inlier]**2))),
                ok=bool(support >= .18 and spans.min() >= .25 and n[2] > .10))


def model_and_torch():
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.path.insert(0, str(ROOT / 'third_party' / 'MoGe'))
    import torch
    from moge.model.v2 import MoGeModel

    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('MoGe-2 Small lock mismatch')
    torch.set_num_threads(1)
    return MoGeModel.from_pretrained(WEIGHTS).eval().requires_grad_(False).cuda(), torch


def estimate(model, torch, rgb):
    start = time.perf_counter()
    with torch.inference_mode():
        image = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float().div_(255)
        pred = model.infer(image, num_tokens=1200, use_fp16=True)
        K = intrinsics(pred['intrinsics'].cpu().numpy(), rgb.shape)
        xyz = pred['points'].cpu().numpy()
    duration = time.perf_counter() - start
    if not np.isfinite(K).all() or np.min(K.diagonal()[:2]) <= 0:
        raise ValueError('Invalid focal length')
    result = plane(xyz)
    return dict(result, K=K, forward_ms=1000*duration, total_ms=1000*(time.perf_counter()-start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model, torch = model_and_torch()
    print('Frozen MoGe-2 Small', torch.__version__, torch.cuda.get_device_name())
    cache = {}
    start = time.perf_counter()
    for split in args.splits:
        rows = []
        for i in range(prepare_j.COUNTS[split]):
            rgb = first(prepare_j.source(split, i))
            key = hashlib.sha256(rgb).hexdigest()
            reused = key in cache
            if not reused:
                cache[key] = estimate(model, torch, rgb)
            rows.append(dict(cache[key], rgb_hash=key, reused=reused))
            if i%32 == 0:
                print(split, i, 'elapsed', round(time.perf_counter()-start, 1), 's')
        target = args.out / (split+'.npz')
        tmp = target.with_suffix('.partial.npz')
        np.savez(tmp, **{name:np.stack([r[name] for r in rows]) for name in rows[0]})
        tmp.replace(target)
        print(split, 'accepted', sum(r['ok'] for r in rows), '/', len(rows))
    items = list(cache.values())
    times = np.array([r['total_ms'] for r in items])[min(8, len(items)-1):]
    report = dict(model='MoGe-2 Small vits-normal', sha256=DIGEST, tokens=1200,
                  splits=args.splits, rgb_only=True, unique=len(cache), torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  wall_seconds=time.perf_counter()-start, warmup=len(items)-len(times),
                  mean_ms=times.mean(), median_ms=np.median(times), p95_ms=np.percentile(times,95))
    (args.out/'run.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(report)


if __name__ == '__main__':
    main()
