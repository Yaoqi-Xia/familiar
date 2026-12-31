"""Paired camera diagnostics for 007-L. Read the locked replay without inference."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_l as s
else:
    import score_l as s


MODELS = ('P3','P4')
CALIBRATION = ('normal_deg','focal_ape','focal_ratio')
CONTROL = ('known_f','known_n')
SHAPES = ('shape_raw','shape')
PERFECT = ('P1_perfect_chart','shape_perfect_chart','P2_perfect_chart')


def flags(pred, arm, n, paired=False, diagnostic=False):
    suffix = '_paired' if paired else ''
    fallback = bool(pred[arm+'_fallback'+suffix])
    invalid = int(pred[arm+'_invalid'+suffix])
    if invalid<0 or invalid>n or (fallback and invalid):
        raise ValueError(f'Invalid fallback counts for {arm}{suffix}')
    if fallback and not diagnostic:
        for branch in ('','_raw'):
            np.testing.assert_array_equal(pred[arm+branch+suffix], pred['P1'+branch+suffix])
    return dict(fallback=fallback, invalid=invalid)


def read_clip(scene, pred):
    if int(pred['seed']) != scene['seed']:
        raise ValueError('Wrong prediction seed')
    n = scene['n']
    truth = scene['virtual']
    row = {key:scene[key] for key in ('n','cluster','exit')}
    row['view'] = str(pred['rgb_hash'])
    e = {}
    row['errors'] = e

    def error(name):
        value = np.asarray(pred['diag_'+name], float)
        if value.shape != (n,) or not np.isfinite(value).all() or (value<0).any():
            raise ValueError(f'Invalid offline trajectory for {name}')
        return value

    for name in ('P1','P2','P1_raw','P2_raw') + MODELS:
        p = np.asarray(pred[name], float)
        s.h.checks(p, truth, name)
        e[name] = s.geo.norm((p-truth)[1:])
    for name in SHAPES + PERFECT:
        e[name] = error(name.lower())
    worst = e['P2_perfect_chart'].max()
    if not np.isclose(worst, float(pred['diag_ideal_max']), atol=1.e-9,rtol=0) or worst>=.005:
        raise ValueError('Full projection with exact camera motion failed')
    for arm in MODELS:
        prefix = 'diag_'+arm+'_'
        present = [prefix+key in pred for key in CALIBRATION + CONTROL]
        if any(present) and not all(present):
            raise ValueError(f'Incomplete {arm} diagnostics')
        m = flags(pred,arm,n)
        row[arm] = m
        # The exporter writes all five diagnostics exactly when its cached estimate is ok.
        m['ok'] = all(present)
        if scene['cluster']>=0:
            m['paired'] = flags(pred,arm,n,True)
        if not m['ok']:
            if not m['fallback'] or ('paired' in m and not m['paired']['fallback']):
                raise ValueError(f'Missing {arm} calibration without fallback')
            continue
        m.update({k:float(pred[prefix+k]) for k in CALIBRATION})
        if (not 0<=m['normal_deg']<=180 or not np.isfinite(m['focal_ratio'])
                or m['focal_ratio']<=0 or not np.isclose(m['focal_ape'], abs(m['focal_ratio']-1))):
            raise ValueError(f'Invalid {arm} calibration')
        for key in CONTROL:
            m[key] = error(arm+'_'+key)
            branch = prefix+key
            fallback = branch+'_fallback' in pred
            if fallback != (branch+'_invalid' in pred):
                raise ValueError(f'Incomplete fallback flags on {branch}')
            rec = flags(pred,branch,n,diagnostic=True) if fallback else dict(fallback=False,invalid=0)
            m[key+'_flags'] = dict(rec,reported=fallback)
    return row


def distribution(x):
    a = np.asarray(x,float)
    if not len(a):
        return None
    q = np.percentile(a, [5,50,95]).tolist()
    return dict(mean=float(a.mean()),p05=q[0],median=q[1],p95=q[2])


def report(rows, series, comparisons):
    """Weight each executed step equally and resample clusters with paired arms."""
    mask = np.concatenate([r['exit'] for r in rows])
    errors = {}
    for name, values in series.items():
        a = np.concatenate(values)
        errors[name] = dict(mean=s.mean(a), p95=s.h.p95(a), exit=s.mean(a[mask]))
    contrasts = {}
    for a,b in comparisons:
        value = s.h.paired(rows,series[a],series[b])
        value['exit'] = s.h.paired(rows,series[a],series[b],'exit')
        contrasts[a+'-'+b] = value
    return dict(errors=errors,contrasts=contrasts)


def coverage(rows, arm, paired=False):
    selected = [r for r in rows if not paired or 'paired' in r[arm]]
    observations = [r[arm]['paired'] if paired else r[arm] for r in selected]
    def took_over(item):
        return item['fallback'] or item['invalid']>0
    return dict(clips=len(selected), steps=sum(r['n'] for r in selected),
                model_ok=sum(r[arm]['ok'] for r in selected),
                fallback=sum(item['fallback'] for item in observations),
                invalid_clips=sum(item['invalid']>0 for item in observations),
                invalid_steps=sum(item['invalid'] for item in observations),
                fallback_steps=sum((r['n'] if v['fallback'] else v['invalid'])
                                   for r,v in zip(selected,observations,strict=True)),
                used=sum(not took_over(item) for item in observations))


def external(rows, arm):
    result = coverage(rows, arm)
    result['paired'] = coverage(rows, arm, True)
    # Match all counterfactual arms on the same regular paths. An adjusted paired
    # click is a separate experiment and does not change regular path eligibility.
    primary = [r for r in rows if r[arm]['ok'] and not r[arm]['fallback']
            and r[arm]['invalid']==0]
    if len(primary)!=result['used']:
        raise ValueError('A used calibration has no diagnostics')
    result['primary_used'] = len(primary)
    result['control_flags'] = {}
    keep = np.ones(len(primary),dtype=bool)
    for name in CONTROL:
        flags_list = [r[arm][name+'_flags'] for r in primary]
        result['control_flags'][name] = dict(
            reported=sum(v['reported'] for v in flags_list),
            fallback=sum(v['fallback'] for v in flags_list),
            invalid_clips=sum(v['invalid']>0 for v in flags_list),
            invalid_steps=sum(v['invalid'] for v in flags_list))
        for j,v in enumerate(flags_list):
            if v['fallback'] or v['invalid']:
                keep[j] = False
    used = [r for j,r in enumerate(primary) if keep[j]]
    result.update(used=len(used),control_excluded=len(primary)-len(used))
    result.update(used_steps=sum(r['n'] for r in used),
                  used_clusters=len({r['cluster'] for r in used}))
    result.update({k:distribution([r[arm][k] for r in used]) for k in CALIBRATION})
    if not used:
        return dict(result,errors={},contrasts={})
    series = {k:[r['errors'][k] for r in used] for k in ('P1',arm)}
    series.update({k:[r[arm][k] for r in used] for k in CONTROL})
    comparisons = [(arm,'P1')] + [(k,base) for k in CONTROL for base in ('P1',arm)]
    result.update(report(used,series,comparisons))
    return result


def summarize(rows):
    clusters = {r['cluster'] for r in rows}
    views = {r['view'] for r in rows}
    if len(clusters)!=len(views) or len({(r['view'],r['cluster']) for r in rows})!=len(views):
        raise ValueError('Camera clusters disagree with first-frame hashes')
    keys = ('P1','P2','P1_raw','P2_raw') + SHAPES + PERFECT
    series = {k:[r['errors'][k] for r in rows] for k in keys}
    comparisons = [('shape'+suffix,base+suffix)
                   for suffix in ('_raw','','_perfect_chart') for base in ('P1','P2')]
    result = report(rows,series,comparisons)
    result.update(clips=len(rows),clusters=len(clusters),steps=sum(r['n'] for r in rows),
                  ideal_max=max(float(a.max()) for a in series['P2_perfect_chart']))
    result.update({arm:external(rows,arm) for arm in MODELS})
    return result


def run(folder, splits):
    result = dict(splits=splits,resamples=s.h.RESAMPLES,seed=s.h.SEED)
    for split in splits:
        rows = []
        for i in range(s.COUNTS[split]):
            file = s.paths.path(folder/split,i)
            try:
                with np.load(file) as pred:
                    rows.append(read_clip(s.scene(split,i),pred))
            except Exception as exc:
                raise ValueError(f'Failed to diagnose {file}') from exc
        result[split] = summary = summarize(rows)
        print(split,'used',{arm:summary[arm]['used'] for arm in MODELS},
              'shape',summary['errors']['shape']['mean'],flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=s.OUT/'pred')
    parser.add_argument('--splits', nargs='+', choices=tuple(s.COUNTS), default=tuple(s.COUNTS))
    parser.add_argument('--output', type=Path, default=s.OUT/'diagnostics.json')
    args = parser.parse_args()
    summary = run(args.folder,args.splits)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp = args.output.with_suffix('.part.json')
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(args.output)
