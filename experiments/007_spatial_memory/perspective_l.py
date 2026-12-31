"""007-L. Replay one locked H3 using body-length commands and five first-view maps."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import agent_h, data_h, prepare_j, runtime_h, scale_i as geo, tracks_h as paths, vision_g
else:
    import agent_h, data_h, prepare_j, runtime_h, scale_i as geo, tracks_h as paths, vision_g


OUT = paths.ROOT / 'perspective_l'
SPLITS = ('val', 'test', 'unseen', 'long', 'fresh')
MODELS = {'P3': 'moge', 'P4': 'geocalib'}


def unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1.e-9:
        raise ValueError('Degenerate plane or heading')
    return v / length


def normalize(m):
    return np.asarray(m, float) * (geo.DISPLAY / geo.center_scale(m))


def from_plane(K, normal, heading):
    """Lift H3 axes to the plane, then find the nearest orthonormal pair.

    Camera coordinates are right, down, forward. +Y on the desk points away
    from the camera at zero yaw. The supplied normal points into the desk.
    """
    f = np.diag(K)[:2]
    n = unit(np.asarray(normal, float))
    if n[2] <= .10 or not np.isfinite(K).all() or min(f) <= 0:
        raise ValueError('Invalid first-view calibration')
    if not np.allclose(K[:2, 2], geo.CENTER, atol=.01):
        raise ValueError('Centered pinhole required')
    xy = np.asarray(heading, float).reshape(2, 3)[:, :2] / f
    tangent = np.column_stack([xy, -(xy @ n[:2]) / n[2]])
    x = unit(tangent[0] + np.cross(n, tangent[1]))
    y = np.cross(x, n)
    return normalize((np.stack([x, y]) * np.r_[f, 1.]).reshape(6))


def geometry(m, click, actions_l, charts):
    """Project the whole commanded path in L. Include the click in both outputs."""
    first = geo.projection(m)
    start = geo.project(np.linalg.inv(first), click)
    q = np.vstack([start, start + np.cumsum(actions_l, axis=0, dtype=float)])
    z = q @ first[2, :2] + 1.
    if (z <= .2).any():
        raise ValueError('Desk projection outside the valid range')
    base = geo.project(first, q[1:])
    depth = (charts[:, 2, :2] * base).sum(-1) + charts[:, 2, 2]
    if (depth <= .18).any():
        raise ValueError('Unstable registration')
    raw = np.vstack([click, geo.project(charts, base).clip(-1280., 1920.)])
    return raw, geo.footprint(m, charts, q, 1.)


def readout(m, click, actions_l, chart, p1):
    """Unsupported clicks use P1. A later invalid projection affects only that step."""
    if m is None:
        return dict(p1, fallback=True, invalid=0)
    try:
        raw, size = geometry(m, click, actions_l, chart)
        invalid = 0
    except ValueError:
        try:
            geometry(m, click, actions_l[:0], chart[:0])
        except ValueError:
            return dict(p1, fallback=True, invalid=0)
        raw, size = p1['raw'].copy(), p1['size'].copy()
        invalid = 0
        for j, d in enumerate(np.cumsum(actions_l, axis=0, dtype=float)):
            try:
                pt, diameter = geometry(m, click, d[None], chart[j:j+1])
                raw[0], size[0] = pt[0], diameter[0]
                raw[j+1], size[j+1] = pt[1], diameter[1]
            except ValueError:
                invalid += 1
    return dict(m=m, raw=raw, size=size, xy=raw+(p1['xy']-p1['raw']),
                fallback=False, invalid=invalid)


def native(batch, prediction, factors):
    m, origin = prediction[4][:2]
    q = origin[:, None] + prediction[5]
    charts = batch['chart'][:, :, 0]
    raw = agent_h.apply_chart(charts, agent_h.project(q, m[:, None]))
    def points(x):
        return torch.cat([batch['start'][:, None], x], dim=1).cpu().numpy()
    size = [geo.footprint(mapping, chart, positions, factor)
            for mapping, chart, positions, factor in zip(m.cpu().numpy(), charts.cpu().numpy(),
                torch.cat([origin[:, None], q], 1).cpu().numpy(), factors, strict=True)]
    return [dict(m=mapping.astype(float)*scale, raw=r, size=s, xy=p)
            for mapping, scale, r, s, p in zip(m.cpu().numpy(), factors, points(raw), size,
                                               points(prediction[0]), strict=True)]


def controls(net, batch):
    """The fixed and normalized adapters both consume the same body-length path."""
    commands = batch['motion'].cpu().numpy().astype(float) / geo.NOMINAL
    device = batch['motion'].device
    def run(steps):
        return net(dict(batch, motion=torch.as_tensor(steps, device=device, dtype=torch.float32)), 'H3')
    fixed = run(commands * geo.NOMINAL)
    p0 = native(batch, fixed, [geo.NOMINAL]*len(commands))
    adapted, factors = zip(*(geo.convert(cmd, m) for cmd, m in
                              zip(commands, fixed[4][0].cpu().numpy(), strict=True)))
    p1 = native(batch, run(np.stack(adapted)), factors)
    return commands, batch['chart'][:, :, 0].cpu().numpy().astype(float), p0, p1


def external(row, h3):
    if bool(row['ok']):
        try:
            return from_plane(row['K'], row['normal'], h3)
        except ValueError:
            pass
    return None


def reference(split, i):
    """Simulator-only branch. Keep the camera, truth and paired clicks out of controls."""
    with np.load(prepare_j.source(split, i)) as z:
        h, world, pair = z['H'], z['world'], int(z['pair'])
        labels = geo.labels(h, world, pair >= 0)
        f = float(z['focal'])
        K = np.array([[f, 0., geo.CENTER[0]], [0., f, geo.CENTER[1]], [0., 0., 1.]])
        n = z['axes'][0, 2].astype(float) * [-1., 1., 1.]
        m = normalize(labels['oracle'])
        np.testing.assert_allclose(from_plane(K, n, m), m, rtol=1.e-7, atol=1.e-7)
        return dict(seed=int(z['seed']), m=m, K=K, normal=n, truth=labels['virtual'],
                    perfect=h[1:] @ np.linalg.inv(h[0]),
                    paired=labels['paired'][0] if pair >= 0 else None)


def diagnostics(ref, estimates, p1, p2, cmd, chart):
    """Decompose error with additional offline interventions, never as P3/P4 inputs."""
    click = p1['xy'][0]
    truth = ref['truth'][1:]
    residual = p1['xy'][1:] - p1['raw'][1:]
    exact = ref['perfect']
    def error(m, charts, correction=0.):
        raw = geometry(m, click, cmd, charts)[0][1:]
        return geo.norm(raw + correction - truth)
    h3 = p1['m']
    shape = from_plane(ref['K'], ref['normal'], h3)
    stats = dict(ideal_max=error(p2['m'], exact).max(),
                 shape_raw=error(shape, chart), shape=error(shape, chart, residual),
                 p1_perfect_chart=error(h3, exact), shape_perfect_chart=error(shape, exact),
                 p2_perfect_chart=error(p2['m'], exact))
    for name, row in estimates.items():
        if not row['ok']:
            continue
        n = unit(row['normal'])
        stats[name+'_normal_deg'] = np.degrees(np.arccos(np.clip(n @ ref['normal'], -1., 1.)))
        stats[name+'_focal_ape'] = abs(row['K'][0, 0]/ref['K'][0, 0]-1.)
        stats[name+'_focal_ratio'] = row['K'][0, 0]/ref['K'][0, 0]
        for suffix, k, normal in (('_known_f', ref['K'], n), ('_known_n', row['K'], ref['normal'])):
            m = from_plane(k, normal, h3)
            diagnostic = readout(m, click, cmd, chart, p1)
            stats[name+suffix] = geo.norm(diagnostic['xy'][1:] - truth)
            for key in ('fallback', 'invalid'):
                stats[name+suffix+'_'+key] = diagnostic[key]
    return stats


def routes(net, batch, refs, ext, rows, paired=False):
    commands, charts, c0, c1 = controls(net, batch)
    for ref, models, out, cmd, chart, p0, p1 in zip(refs, ext, rows, commands, charts, c0, c1, strict=True):
        click = p1['xy'][0]
        arms = dict(P0=p0, P1=p1)
        for name, row in models.items():
            m = external(row, p1['m'])
            arms[name] = readout(m, click, cmd, chart, p1)
        arms['P2'] = readout(ref['m'], click, cmd, chart, p1)
        if arms['P2']['fallback'] or arms['P2']['invalid']:
            raise ValueError('Oracle must be defined')
        for name, item in arms.items():
            if paired:
                out[name+'_paired'] = item['xy']
                out[name+'_raw_paired'] = item['raw']
            else:
                out[name] = item['xy']
                for key in ('raw','size','m'):
                    out[name+'_'+key] = item[key]
            if name in MODELS:
                suffix = '_paired' if paired else ''
                for key in ('fallback','invalid'):
                    out[name+'_'+key+suffix] = item[key]
        if not paired:
            checks = diagnostics(ref, models, p1, arms['P2'], cmd, chart)
            if checks['ideal_max'] >= .005:
                raise ValueError(('Oracle mismatch', checks['ideal_max']))
            out.update({'diag_'+key:value for key,value in checks.items()})


def cached(out, split):
    items = [{} for _ in range(prepare_j.COUNTS[split])]
    hashes = None
    for arm, folder in MODELS.items():
        with np.load(out/folder/(split+'.npz')) as z:
            if hashes is not None:
                np.testing.assert_array_equal(z['rgb_hash'], hashes)
            hashes = z['rgb_hash']
            keys = ('normal','K','ok')
            data = {key:z[key] for key in keys}
            if len(hashes) != len(items):
                raise ValueError('Incomplete RGB cache')
            for i, item in enumerate(items):
                item[arm] = {key:data[key][i] for key in keys}
    return items, hashes


def check_archive(split, i, row, maxima):
    if split == 'fresh':
        return
    with np.load(paths.path(paths.ROOT/'scale_20261228'/'pred'/split, i)) as z:
        for name, old in [('P0','H3_I0'),('P1','H3_I4'),('P1_size','H3_size'),
                          ('P0_paired','H3_fixed'),('P1_paired','H3_paired')]:
            if name in row:
                d = float(np.max(abs(z[old]-row[name])))
                if not np.isfinite(d) or d >= .005:
                    raise ValueError((split, i, name, d))
                maxima[name] = max(maxima.get(name,0.), d)


@torch.inference_mode()
def run(out, splits, device):
    vision_g.prepare()
    net = runtime_h.restore(paths.OUT, 'H3', device)
    lock = json.loads((paths.OUT/'locked.json').read_text())
    start = time.monotonic()
    for split in splits:
        ext, hashes = cached(out, split)
        stats = dict(seed=lock['seed'], sha256=lock['best']['H3']['sha256'], split=split,
                     reference_px=geo.DISPLAY, archive_max={}, fallback={}, ideal_max=0.,
                     clips=len(ext), steps=0)
        block = 1 if split=='long' else 16
        for offset in range(0, len(ext), block):
            ids = range(offset, min(offset+block,len(ext)))
            refs = [reference(split,i) for i in ids]
            inputs = [prepare_j.sample(split,i,supervision=False) for i in ids]
            batch = data_h.stack(inputs, device)
            rows = [dict(seed=r['seed'],rgb_hash=hashes[i]) for i,r in zip(ids,refs,strict=True)]
            models = [ext[i] for i in ids]
            routes(net,batch,refs,models,rows)
            ix = [k for k,r in enumerate(refs) if r['paired'] is not None]
            if ix:
                subset = {k:v[ix] for k,v in batch.items()}
                starts = np.stack([refs[k]['paired'] for k in ix])
                if ((starts<0.) | (starts>[639.,359.])).any():
                    raise ValueError('Invalid adjusted click')
                subset['start'] = torch.as_tensor(starts,device=device,dtype=torch.float32)
                routes(net,subset,[refs[k] for k in ix],[models[k] for k in ix],
                       [rows[k] for k in ix],paired=True)
            for i,row in zip(ids, rows, strict=True):
                check_archive(split,i,row,stats['archive_max'])
                stats['steps'] += len(row['P0'])-1
                stats['ideal_max'] = max(stats['ideal_max'],float(row['diag_ideal_max']))
                for key,item in row.items():
                    if '_fallback' in key or '_invalid' in key:
                        stats['fallback'][key] = stats['fallback'].get(key,0)+int(item)
                paths.save(paths.path(out/'pred'/split,i),**row)
        (out/'pred'/(split+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False))
        print(stats, round(time.monotonic()-start,1), 's', flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    run(args.out,args.splits,args.device)
