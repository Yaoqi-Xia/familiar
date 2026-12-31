"""007-K. Frozen RGB observations and simulator-only desk-plane supervision."""
from pathlib import Path
import io
import zipfile

import numpy as np
import torch

if __package__:
    from . import agent_h, data_h, prepare_j, tracks_h, runtime_h, train_h, vision_g
else:
    import agent_h, data_h, prepare_j, tracks_h, runtime_h, train_h, vision_g

OUT = tracks_h.ROOT / "projection_k"
ARCHIVE = tracks_h.ROOT / "storage_20261228"
COUNTS = prepare_j.COUNTS
DIST = (5, 15, 30, 50)
ANGLES = np.arange(8) * (np.pi / 4)


def label_file(archive, split, i):
    if archive is None:
        return np.load(prepare_j.source(split, i))
    return np.load(io.BytesIO(archive.read(f"data_h/{split}/group_{i:04d}.npz")))


def source(split, i, archive=None):
    """Clean H3 caches. Include plane, truth and world targets only on development splits."""
    if split not in ('train', 'trainlong', 'val', 'pilot'):
        raise ValueError(split)
    root = tracks_h.OUT
    with np.load(tracks_h.path(root / 'visual' / split, i)) as obs:
        desc, grid = obs['desc'], obs['grid']
    with np.load(tracks_h.path(root / 'tracks' / split, i)) as f:
        tracks, info, short, long = (f[key] for key in ('tracks','info','short','long'))
    with label_file(archive, split, i) as f:
        xy, motion, h, world = (f[key] for key in ('xy','actions','H','world'))
    obs = data_h.assemble(desc, grid, tracks, info, short, long, xy[0], motion)
    y = data_h.targets(h, tracks, xy, motion)
    with np.load(tracks_h.path(root / 'plane_exact' / split, i)) as f:
        y['plane'] = f['desk']
    y['match'] &= y['plane']
    return dict(**obs, **y, world_cm=world * 100)


def development(split, device):
    """Build one compact training tensor set from the original H label archive."""
    if split not in ('train', 'trainlong', 'val', 'pilot'):
        raise ValueError(split)
    pack = ARCHIVE / f"data_h_{split}_labels.zip"
    archive = zipfile.ZipFile(pack) if split.startswith('train') else None
    chunks = []
    try:
        for first in range(0, COUNTS[split], 64):
            rows = [source(split, i, archive)
                    for i in range(first, min(first + 64, COUNTS[split]))]
            chunks.append(data_h.stack(rows, device, data_h.INPUTS + data_h.TARGETS + ('world_cm',)))
    finally:
        if archive is not None:
            archive.close()
    return {k: torch.cat([part[k] for part in chunks]) for k in chunks[0]}


def grid(device):
    # In centimeters. Targets are hypothetical plane points, not collision-free moves.
    x = torch.linspace(-49, 49, 8, device=device)
    y = torch.linspace(-42, 28, 8, device=device)
    return torch.cartesian_prod(x, y)


def point_errors(click, delta, true, estimate):
    """Use known motion offsets to test two mappings anchored at the same input pixel."""
    def predict(m):
        q = agent_h.local_position(click, m)
        return agent_h.project(q[:, None] + delta, m[:, None])
    goal = predict(true)
    error = predict(estimate) - goal
    keep = (goal[..., 0] >= 0) & (goal[..., 0] < 640) & (goal[..., 1] >= 0) & (goal[..., 1] < 360)
    return error, keep


def probe_geometry(h, m):
    """Nine desk starts, eight headings, four distances. Score directly against MuJoCo H."""
    x, y = np.meshgrid([-.22, 0., .22], [-.36, -.19, -.02])
    start = np.stack((x,y), -1).reshape(-1, 2)
    motion = np.stack([np.cos(ANGLES), np.sin(ANGLES)], -1)[None] * np.array(DIST)[:, None, None]
    world = start[:, None, None, :] + motion[None] / 100
    def uv(xy):
        p = xy @ h[:, :2].T + h[:, 2]
        return p[..., :2] / p[..., 2:], p[..., 2] > 0
    click, a = uv(start)
    goal, b = uv(world)
    def inside(p):
        return ((p >= 0) & (p < [640, 360])).all(-1)
    valid = (inside(click) & a)[:, None, None] & inside(goal) & b
    valid &= (np.abs(world) <= [.87, .50]).all(-1)
    q = agent_h.local_position(torch.as_tensor(click), m)
    predicted = agent_h.project(q[:, None, None] + torch.as_tensor(motion), m).numpy()
    return np.where(valid, np.linalg.norm(predicted - goal, axis=-1), np.nan)


def geometry_stats(m, truth):
    def scale(c):
        a,b,_,d,e,_ = c.T
        return np.sqrt(np.abs(a*e - b*d))
    def angle(u,v):
        return np.degrees(np.abs(np.arctan2(u[:,0]*v[:,1] - u[:,1]*v[:,0], (u*v).sum(1))))
    return dict(center_scale_mape_pct=float(100*np.mean(np.abs(scale(m)/scale(truth)-1))),
                x_axis_angle_deg=float(angle(m[:,:2],truth[:,:2]).mean()),
                y_axis_angle_deg=float(angle(m[:,3:5],truth[:,3:5]).mean()),
                depth_gradient_l2_per_cm=float(np.linalg.norm((m-truth)[:,[2,5]],axis=1).mean()))


@torch.inference_mode()
def diagnose(model, split):
    if split not in ('pilot', 'val', 'test', 'unseen', 'fresh'):
        raise ValueError(split)
    root = prepare_j.OUT if split == 'fresh' else tracks_h.OUT
    h, data, truth = [], [], []
    for i in range(COUNTS[split]):
        with np.load(tracks_h.path(root/'visual'/split, i)) as f:
            data.append(f['desc'][0])
        with np.load(prepare_j.source(split,i)) as f:
            h.append(f['H'][0])
        # Center-based cm conversion used by H. Cross-check below in pixel space.
        inv = np.linalg.solve(h[-1], [319.5,179.5,1.])
        coeff = h[-1][:,:2].copy()
        coeff[:2] -= data_h.CENTER[:,None] * coeff[2]
        truth.append((coeff.T * inv[2] * .01).reshape(6))
    device = model.center.device
    m = model.space.geometry(torch.tensor(np.stack(data), device=device, dtype=torch.float32))[0]
    m = m.double().cpu()
    error = np.stack([probe_geometry(x, y) for x,y in zip(h,m,strict=True)])
    exact = np.stack([probe_geometry(x, torch.as_tensor(y)) for x,y in zip(h,truth,strict=True)])
    if not np.array_equal(np.isnan(exact), np.isnan(error)) or np.nanmax(exact) > .002:
        raise ValueError(f'Invalid projection check {np.nanmax(exact)}')
    def metrics(d):
        valid = d[np.isfinite(d)]
        return dict(count=len(valid),mean=float(valid.mean()),p95=float(np.percentile(valid,95)))
    return dict(geometry_stats(m.numpy(), np.stack(truth)), all=metrics(error),
                max_oracle_px=float(np.nanmax(exact)), frames=len(data),
                distance={str(d): metrics(error[:,:,i]) for i,d in enumerate(DIST)},
                origin={str(i): metrics(error[:,i]) for i in range(9)},
                heading={str(i*45): metrics(error[...,i]) for i in range(8)})


if __name__ == '__main__':
    vision_g.prepare()
    OUT.mkdir(exist_ok=True)
    net = runtime_h.restore(tracks_h.OUT, 'H3', 'cpu')
    result = {s:diagnose(net,s) for s in ('pilot','val')}
    train_h.json_write(OUT/'k0.json',result)
    print(result['val'])
