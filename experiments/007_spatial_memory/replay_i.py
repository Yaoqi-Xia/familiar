"""007-I frozen replays and readout interventions. No optimizer or training data."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import agent_h, data_h, runtime_h, scale_i as geo, tracks_h as paths, vision_g
else:
    import agent_h, data_h, runtime_h, scale_i as geo, tracks_h as paths, vision_g


OUT = paths.ROOT / 'scale_20261228'
SEEDS = (70801, 70802, 70803)
ARMS = ('H3', 'H4')
SPLITS = ('val', 'test', 'unseen', 'long')


def record(split, i):
    with np.load(paths.source(split, i)) as z:
        if not np.isclose(2 * z['radius_m'] * 100, geo.NOMINAL) or int(z['fps']) != 15:
            raise ValueError('Unexpected body or time unit')
        h, world, anchor = z['H'], z['world'], z['anchor']
        pair = int(z['pair'])
        info = geo.labels(h, world, pair >= 0)
        np.testing.assert_allclose(info['truth'], z['xy'], atol=.0001, rtol=0)
        np.testing.assert_allclose(z['actions'], np.diff(world, axis=0) * 100, atol=1e-6)
        info.update(kind=z['kind'], pair=pair, outside=((anchor < 0) | (anchor > [639, 359])).any(-1),
                    seed=z['seed'], distance=geo.norm(world - world[0]) / .05)
    return info, h


def coordinates(data, prediction):
    return torch.cat([data['start'][:, None], prediction[0]], 1).cpu().numpy()


def native_map(m, start, delta, chart):
    q = agent_h.local_position(start, m) + delta
    return agent_h.apply_chart(chart, agent_h.project(q, m))


def intervention(data, prediction, row, h, arm, k):
    """Use the original pixel residual for I1-I3, as in the H4 diagnostic."""
    point = prediction[0][k]
    m = prediction[4][0][k]
    delta = prediction[5][k]
    start = data['start'][k]
    chart = data['chart'][k, :, int(arm == 'H4')]
    original = native_map(m, start, delta, chart)
    residual = point - original
    true_m = torch.as_tensor(row['oracle'], dtype=m.dtype, device=m.device)
    estimated = m.cpu().numpy()
    factor = geo.center_scale(row['oracle']) / geo.center_scale(estimated)
    # Explicit length coordinates, with no unit-dependent clamping on the inverse.
    in_lengths = geo.projection(estimated * geo.NOMINAL)
    initial = geo.project(np.linalg.inv(in_lengths), start.cpu().numpy())
    movement = (data['motion'][k].cpu().numpy().astype(float) / geo.NOMINAL).cumsum(0)
    i1 = geo.project(chart.cpu().numpy(), geo.project(in_lengths, initial + movement))
    scaled = native_map(m, start, delta * factor, chart)
    full = native_map(true_m, start, delta, chart)
    perfect = h[1:] @ np.linalg.inv(h[0])
    ideal_base = agent_h.project(agent_h.local_position(start, true_m) + delta, true_m)
    ideal = geo.project(perfect, ideal_base.cpu().numpy())
    # Isolate registration under ideal first geometry and vice versa.
    base = agent_h.project(agent_h.local_position(start, m) + delta, m)
    calibrated = agent_h.project(agent_h.local_position(start, m) + delta * factor, m)
    click = start.cpu().numpy()[None]
    paths_xy = dict(I1=i1 + residual.cpu().numpy(), I2=(scaled + residual).cpu().numpy(),
                    I3=(full + residual).cpu().numpy(), raw0=original.cpu().numpy(),
                    raw2=scaled.cpu().numpy(), raw3=full.cpu().numpy(),
                    initial_only=geo.project(perfect, base.cpu().numpy()),
                    shape_only=geo.project(perfect, calibrated.cpu().numpy()))
    row.update({arm + '_' + name: np.concatenate([click, xy]) for name, xy in paths_xy.items()})
    row[arm + '_scale'] = geo.center_scale(estimated)
    row[arm + '_ideal_max'] = geo.norm(ideal - row['truth'][1:]).max()


def virtual_replay(net, arm, data, estimates, clicks=None):
    """RGB-only geometry plus length commands. Do not pass the target or true size."""
    commands = data['motion'].cpu().numpy().astype(float) / geo.NOMINAL
    adapted = [geo.convert(a, m) for a, m in zip(commands, estimates, strict=True)]
    device = data['motion'].device
    replay = dict(data, motion=torch.as_tensor(np.stack([x for x, _ in adapted]), device=device))
    if clicks is not None:
        replay['start'] = torch.as_tensor(clicks, device=device, dtype=torch.float32)
    prediction = net(replay, arm)
    m, origin = prediction[4][:2]
    q = torch.cat([origin[:, None], origin[:, None] + prediction[5]], 1).cpu().numpy()
    chart = data['chart'][:, :, int(arm == 'H4')].cpu().numpy()
    diameters = [geo.footprint(coeff, c, pos, length)
                 for coeff, c, pos, (_, length) in zip(m.cpu().numpy(), chart, q, adapted, strict=True)]
    return coordinates(replay, prediction), diameters


@torch.inference_mode()
def replay_block(rows, matrices, inputs, nets, device):
    batch = data_h.stack(inputs, device)
    for arm, net in nets.items():
        prediction = net(batch, arm)
        native = coordinates(batch, prediction)
        estimates = prediction[4][0].cpu().numpy()
        virtual, sizes = virtual_replay(net, arm, batch, estimates)
        for k, row in enumerate(rows):
            row[arm + '_I0'] = native[k]
            intervention(batch, prediction, row, matrices[k], arm, k)
            row[arm + '_I4'] = virtual[k]
            row[arm + '_size'] = sizes[k]
        paired = [i for i, r in enumerate(rows) if r['pair'] >= 0]
        if paired:
            subset = {k: v[paired] for k, v in batch.items()}
            starts = np.stack([rows[i]['paired'][0] for i in paired])
            if ((starts < 0) | (starts > [639, 359])).any():
                raise ValueError('Matched initial click outside the image')
            xy, _ = virtual_replay(net, arm, subset, estimates[paired], starts)
            # Give both controls the exact same initial placements and length commands.
            subset['start'] = torch.as_tensor(starts, device=device, dtype=torch.float32)
            fixed = coordinates(subset, net(subset, arm))
            commands = subset['motion'].cpu().numpy().astype(float) / geo.NOMINAL
            local = [geo.at_click(a, m, click) for a, m, click in
                     zip(commands, estimates[paired], starts, strict=True)]
            subset['motion'] = torch.as_tensor(np.stack(local), device=device)
            reset = coordinates(subset, net(subset, arm))
            for j, i in enumerate(paired):
                rows[i][arm + '_paired'] = xy[j]
                rows[i][arm + '_fixed'] = fixed[j]
                rows[i][arm + '_reset'] = reset[j]


def run(out, seeds, splits, device):
    vision_g.prepare()
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    for seed in seeds:
        primary = seed == SEEDS[0]
        folder = 'pred' if primary else f'rep_{seed}'
        nets = {a: runtime_h.restore(paths.OUT, a, device, None if primary else seed) for a in ARMS}
        stats = dict(seed=seed, reference_px=geo.DISPLAY, nominal_cm=geo.NOMINAL,
                     device=device, splits={})
        for split in splits:
            if split == 'val' and not primary:
                continue
            print(seed, split, 'start', flush=True)
            maximum = dict(reproduction=0., unit=0., ideal=0.)
            size = 1 if split == 'long' else 16
            for offset in range(0, paths.COUNTS[split], size):
                ids = range(offset, min(offset + size, paths.COUNTS[split]))
                inputs = [data_h.sample(paths.OUT, split, i, supervision=False) for i in ids]
                rows, matrices = zip(*(record(split, i) for i in ids))
                replay_block(rows, matrices, inputs, nets, device)
                for i, row in zip(ids, rows, strict=True):
                    for a in ARMS:
                        native = row[a + '_I0']
                        if split != 'val':
                            with np.load(paths.path(paths.OUT / folder / split, i)) as old:
                                discrepancy = float(geo.norm(native - old[a]).max())
                                maximum['reproduction'] = max(maximum['reproduction'], discrepancy)
                        change = float(geo.norm(row[a + '_I1'] - native).max())
                        maximum['unit'] = max(maximum['unit'], change)
                        maximum['ideal'] = max(maximum['ideal'], float(row[a + '_ideal_max']))
                    if not np.isfinite(list(maximum.values())).all() or max(maximum.values()) >= .005:
                        raise ValueError((seed, split, i, maximum))
                    paths.save(paths.path(out / folder / split, i), **row)
            stats['splits'][split] = maximum
            print(seed, split, maximum, round(time.monotonic()-start, 1), flush=True)
        (out / folder / 'checks.json').write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    run(args.out, args.seeds, args.splits, args.device)
