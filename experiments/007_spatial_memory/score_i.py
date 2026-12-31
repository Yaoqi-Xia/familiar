"""Score frozen 007-I paths against their declared task and independent simulator geometry."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import scale_i as geo, score_h, tracks_h as paths
else:
    import scale_i as geo, score_h, tracks_h as paths

OUT = paths.ROOT / "scale_20261228"
STAGES = ('I0', 'I1', 'I2', 'I3', 'I4')
BINS = [0, 1, 3, 6, 9, np.inf]
SEEDS = (70801, 70802, 70803)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def spread(points):
    pts = np.asarray(points)
    return mean(geo.norm(pts - np.roll(pts, 1, axis=0)))


def read(out, folder, split):
    rows = []
    for i in range(paths.COUNTS[split]):
        file = paths.path(folder / split, i)
        with np.load(file) as pred, np.load(paths.path(out / "clearance" / split, i)) as audit:
            row = dict(pred)
            for k in ('virtual', 'paired'):
                if k in row:
                    np.testing.assert_allclose(row[k], audit[k], atol=1.e-6, rtol=0)
            np.testing.assert_allclose(row['length_m'], audit['length'], rtol=1.e-9)
            row['safe'] = audit['safe'][1:]
            if 'paired' in row:
                row['paired_ok'] = bool(audit['paired_safe'].all())
        with np.load(paths.source(split, i)) as f:
            if int(row['seed']) != int(f['seed']):
                raise ValueError(file)
            row['inv'] = np.linalg.inv(f['H'])
            np.testing.assert_allclose(geo.project(row['inv'], row['truth']), f['world'],
                                       rtol=0., atol=1.e-7)
            active = np.flatnonzero(geo.norm(f['actions']) > 1.e-6)
        row['kind'] = str(row['kind'])
        row['n'] = len(row['truth']) - 1
        row['cluster'] = int(row['pair']) if row['pair'] >= 0 else -i - 1
        row['exit'] = row['outside'][1:]
        row['hold'] = np.zeros(row['n'], bool)
        if row['kind'] == 'hold' and active.size:
            row['hold'][active[-1] + 1:] = True
        rows.append(row)
    return rows


def matched(rows, arm, stage):
    groups = {}
    for r in rows:
        if r['cluster'] >= 0:
            groups.setdefault(r['cluster'], []).append(r)
    virtual = stage in ('I4', 'fixed', 'reset')
    stats = []
    for key, group in groups.items():
        if len(group) != 3:
            raise ValueError(f'Expected 3 starts in group {key}')
        target = np.stack([r['paired' if virtual else 'truth'][-1] for r in group])
        if spread(target) > .001:
            raise ValueError('Different goals in one matched trial')
        scales = [r[arm + '_scale'] for r in group]
        if np.ptp(scales) > 1.e-4:
            raise ValueError('Different first scales for identical views')
        key = arm + ('_paired' if stage == 'I4' else '_' + stage)
        for r in group:
            score_h.checks(r[key], r['paired' if virtual else 'truth'], key)
        end = np.stack([r[key][-1] for r in group])
        stats.append(dict(id=key, spread=spread(end), error=mean(geo.norm(end - target)),
                          feasible=not virtual or all(r['paired_ok'] for r in group)))
    clean = [s for s in stats if s['feasible']]
    return dict(triples=len(stats), spread=mean([s['spread'] for s in stats]),
                miss=mean([s['error'] for s in stats]), feasible_triples=len(clean),
                feasible_spread=mean([s['spread'] for s in clean]), groups=stats)


def measures(rows, arm, stage):
    is_virtual = stage == 'I4'
    name = 'virtual' if is_virtual else 'truth'
    errors, lengths, steps, slips = [], [], [], []
    for r in rows:
        p, target = r[arm + '_' + stage].astype(float), r[name]
        score_h.checks(p, target, stage)
        err = p - target
        true_l = float(r['length_m']) if is_virtual else .05
        desk = (geo.project(r['inv'], p) - geo.project(r['inv'], target)) / true_l
        errors.append(geo.norm(err[1:]))
        steps.append(geo.norm(np.diff(err, axis=0)))
        lengths.append(geo.norm(desk[1:]))
        slips.append(geo.norm(np.diff(desk, axis=0)))
    px, units, step = map(np.concatenate, (errors, lengths, steps))
    outside, hold, safe = [np.concatenate([r[k] for r in rows]) for k in ('exit', 'hold', 'safe')]
    ends = np.array([e[-1] for e in errors])
    kinds = np.array([r['kind'] for r in rows])
    distance = np.concatenate([r['distance'][1:] for r in rows])
    report = dict(steps=len(px), mean=mean(px), median=float(np.median(px)),
                  p95=float(np.percentile(px, 95)), step_px=mean(step),
                  step_l=mean(np.concatenate(slips)), mean_l=mean(units),
                  half_l=mean(units <= .5), exit=mean(px[outside]), exit_n=int(outside.sum()),
                  exit_l=mean(units[outside]), exit_half=mean(units[outside] <= .5),
                  hold=mean(px[hold]), hold_n=int(hold.sum()), loop_end=mean(ends[kinds == 'loop']),
                  matched=matched(rows, arm, stage), by_net_distance_l={})
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        mask = (distance >= lo) & (distance < hi)
        report['by_net_distance_l'][str(lo)] = dict(n=int(mask.sum()), mean=mean(px[mask]),
                                                   mean_l=mean(units[mask]), inside=mean(px[mask & ~outside]))
    n = np.array([r['n'] for r in rows])
    report['duration'] = {}
    for seconds in (30, 60, 120):
        at = n == 15 * seconds
        if at.any():
            asleep = at & (kinds == 'sleep')
            report['duration'][str(seconds)] = dict(mean=mean(px[np.repeat(at, n)]),
                sleep_end=mean(ends[asleep]), sleep=mean(px[np.repeat(asleep, n)]),
                loop_end=mean(ends[at & (kinds == 'loop')]), sleep_clips=int(asleep.sum()))
    if is_virtual:
        entire = np.repeat([r['safe'].all() for r in rows], n)
        size_pred = np.concatenate([r[arm + '_size'][1:] for r in rows])
        size_truth = np.concatenate([r['virtual_size'][1:] for r in rows])
        size_error = np.abs(size_pred / size_truth - 1.)
        if not np.isfinite(size_error).all():
            raise ValueError('Invalid footprint diameter')
        report.update(feasible_steps=int(safe.sum()), feasible=mean(px[safe]),
                      feasible_exit=mean(px[safe & outside]), clean_clips=mean(px[entire]),
                      size_mape=mean(size_error), size_p95=float(np.percentile(size_error, 95)),
                      fixed_size_mape=mean(abs(geo.DISPLAY / size_truth - 1.)),
                      size_ok=mean(size_error < .10))
    return report, errors


def discrepancy(rows, arm, key, goal):
    return [geo.norm(r[arm + '_' + key][1:] - r[goal][1:]) for r in rows]


def summarize(rows, arm, bootstrap):
    result, errors = {}, {}
    for s in STAGES:
        result[s], errors[s] = measures(rows, arm, s)
    result['matched_controls'] = {k: matched(rows, arm, k) for k in ('fixed', 'reset')}
    for key, goal in (('I4', 'truth'), ('I0', 'virtual'), ('raw0', 'truth'),
                      ('raw2', 'truth'), ('raw3', 'truth'), ('initial_only', 'truth'),
                      ('shape_only', 'truth')):
        label = key + '_on_' + goal
        errors[label] = discrepancy(rows, arm, key, goal)
        d = np.concatenate(errors[label])
        result[label] = dict(mean=mean(d), exit=mean(d[np.concatenate([r['exit'] for r in rows])]))
    true_length = np.array([r['length_m'] for r in rows]) * 100
    ratios = np.array([r[arm + '_scale'] for r in rows]) * true_length / geo.DISPLAY
    result['calibration'] = dict(mape=mean(abs(ratios - 1.)), median=float(np.median(ratios)),
        p95=float(np.percentile(abs(ratios - 1.), 95)),
        length_cm=np.percentile(true_length, [0, 5, 50, 95, 100]).tolist())
    if bootstrap:
        result['comparisons'] = {}
        for left, right in [('I2', 'I0'), ('I3', 'I2'), ('I3', 'I0'), ('I4', 'I0_on_virtual'),
                            ('I4_on_truth', 'I0'), ('raw2_on_truth', 'raw0_on_truth')]:
            result['comparisons'][left + '-' + right] = {
                mask or 'all': score_h.paired(rows, errors[left], errors[right], mask=mask)
                for mask in (None, 'exit')}
    return result


def run(out):
    reference = json.loads((paths.OUT / "diagnostics.json").read_text())
    audit = json.loads((out / "clearance/clearance.json").read_text())
    report = dict(primary=SEEDS[0], px_per_length=geo.DISPLAY, clearance=audit, runs={})
    for seed in SEEDS:
        primary = seed == SEEDS[0]
        folder = out / ('pred' if primary else 'rep_' + str(seed))
        checks = json.loads((folder / "checks.json").read_text())
        if checks['seed'] != seed or checks['reference_px'] != geo.DISPLAY:
            raise ValueError('Wrong run')
        run = dict(checks=checks)
        for split in (['val'] if primary else []) + ['test', 'unseen', 'long']:
            rows = read(out, folder, split)
            arms = {a: summarize(rows, a, primary and split != 'val') for a in ('H3', 'H4')}
            if primary and split == 'test':
                for k in ('mean', 'exit', 'p95'):
                    np.testing.assert_allclose(arms['H4']['I3'][k], reference['correct_scale'][k],
                                               atol=.005, rtol=0)
            run[split] = arms
            print(seed, split, {a: [round(t[s]['mean'], 3) for s in STAGES]
                                for a, t in arms.items()}, flush=True)
        run['gates'] = {}
        for a in ('H3', 'H4'):
            run['gates'][a] = {}
            for stage in STAGES:
                test, long = run['test'][a][stage], run['long'][a][stage]
                run['gates'][a][stage] = dict(exit=test['exit'] < 6.,
                    matched=test['matched']['spread'] < 3., loop=long['loop_end'] < 5.,
                    sleep=long['duration']['120']['sleep_end'] < 3.)
        report['runs'][str(seed)] = run
    (out / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    run(parser.parse_args().out)
