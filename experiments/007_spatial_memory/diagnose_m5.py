"""Separate registration and projection for A, and measure fixed-reference coverage."""
import hashlib
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import base_m, score_m5, scale_i as geo, tracks_h, view_m5 as model
else:
    import base_m, score_m5, scale_i as geo, tracks_h, view_m5 as model


def audit(row,pred,old):
    """Offline-only substitutions of one factor in M0 at a time."""
    n = row['n']
    target = row['virtual'][1:]
    main,product = score_m5.cohorts(row)
    inv = row['inv']
    # Exact camera registration, retaining initial learned placement and shape.
    first = old['first'][1:].astype(float)
    chart = np.linalg.inv(inv[1:])@inv[0]
    registered = geo.project(chart,first)
    # Exact initial projection and L, retaining the estimated adjacent alignment.
    projected = model.transform(old['chart'].astype(float),row['static'])
    perfect = geo.project(chart,row['static'])
    np.testing.assert_allclose(perfect,target,atol=.0001,rtol=0)
    err = {a:geo.norm(pred[a][1:]-target) for a in 'ABCDFGH'}
    origin = pred['true_origin']
    err.update({a+'_origin':geo.norm(pred[a+'_origin']-origin) for a in 'ADF'})
    err.update(exact_registration=geo.norm(registered-target),
               exact_first=geo.norm(projected-target),
               estimated_unit_with_true_view=geo.norm(pred['E_native']-target),
               exact_both=geo.norm(pred['exact']-target))
    for a,fallback in [('D','B'),('F','B'),('G','A')]:
        rejected = ~pred[a+'_accept']
        np.testing.assert_allclose(pred[a][1:][rejected],pred[fallback][1:][rejected],rtol=0,atol=1.e-7)
    for key in ('B_ok','H_ok','D_accept','F_accept','G_accept','ref_support','C_weight'):
        err[key] = pred[key]
    motionless = row['kind']=='sleep'
    if motionless:
        np.testing.assert_allclose(pred['A'],pred['B'],atol=.001,rtol=0)
    err.update(main=np.full(n,main),product=np.full(n,product),sleep=np.full(n,motionless),
               exit=row['exit'],distance=row['distance'],safe=row['safe'])
    return err


def describe(data):
    x = {key:np.concatenate([r[key] for r in data]) for key in data[0]}
    main = x['main']
    def summarize(mask):
        count = int(mask.sum())
        if not count:
            return dict(steps=0)
        means = {k:float(v[mask].mean()) for k,v in x.items()
                 if k not in ('main','product','sleep','exit')}
        return dict(steps=count,**means)
    def breakdown(mask):
        measures = summarize(mask)
        good = x['G_accept']
        measures.update(multi_yes=summarize(mask&good),multi_no=summarize(mask&~good),
                        origin_gt9=summarize(mask&(x['A_origin']>9.)),
                        large_miss=summarize(mask&(x['A']>20.)),
                        enough_points=summarize(mask&(x['ref_support']>=10)))
        return measures
    return dict(all=breakdown(np.ones_like(main)),main=breakdown(main),
                product=breakdown(x['product']),exit=summarize(x['exit']),
                sleep=summarize(main&x['sleep']),moving=summarize(main&~x['sleep']),
                by_net_l={str(lo):summarize(main&(x['distance']>=lo)&(x['distance']<hi))
                          for lo,hi in zip((0,1,3,6,9),(1,3,6,9,np.inf),strict=True)})


def run():
    p = Path(__file__).parent
    out = model.OUT
    digest = lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    code = {f.name:digest(f) for f in p.glob('*_m5.py') if not f.name.startswith('test_')}
    read = lambda part:json.loads((out/part).read_text())
    scores = read('scores.json')
    benchmark = read('benchmark.json')
    report = dict(sources=code,coverage={},reference_thresholds=dict(mean=9.,mean_l=.35,p95=28.,
                  long_mean=10.,fps=30.),excluded=['matched spread','exit in the in-frame scope'])
    for split in model.SPLITS:
        checks = read('maps/'+split+'.json')
        refs = read('refs/'+split+'.json')
        if refs['sha256']!=code['refs_m5.py']:
            raise ValueError('Reference source mismatch')
        if (checks['sha256']!=read('maps/val.json')['sha256'] or
            checks['steps']!=refs['steps'] or checks['steps']!=scores[split]['all']['steps']):
            raise ValueError('Incomplete or mixed replay')
        rows = []
        for i in range(checks['clips']):
            row = score_m5.base.scene(split,i)
            with np.load(tracks_h.path(out/'pred'/split,i)) as pred, np.load(
                    tracks_h.path(base_m.OUT/'base'/split,i)) as old:
                rows.append(audit(row,pred,old))
        stats = describe(rows)
        for scope in ('main','all','product'):
            a = stats[scope]
            b = scores[split][scope]
            if a['steps']!=b['steps']:
                raise ValueError('Incorrect cohort')
            if not a['steps']:
                continue
            for arm in 'ABCDFGH':
                np.testing.assert_allclose(a[arm],b[arm]['mean'],rtol=0,atol=1.e-7)
        report[split] = stats
        report['coverage'][split] = checks
        print(split,stats['main']['steps'],stats['main']['G_accept'],flush=True)
    report['scoped_checks'] = {}
    for arm in 'ABCDFG':
        t = benchmark[arm]
        if t['steps']['frames']!=768 or t['decision_changes'] or t['max_delta']>=.005:
            raise ValueError('Live replay mismatch '+arm)
        report['scoped_checks'][arm] = {}
        for scope in ('all','main','product'):
            short = scores['test'][scope][arm]
            limits = report['reference_thresholds']
            v = {k:short[k] for k in ('mean','mean_l','p95')}
            v.update(long_mean=scores['long'][scope][arm]['mean'],fps=t['steps']['fps'])
            check = {k:v[k]<lim if k!='fps' else v[k]>=lim for k,lim in limits.items()}
            report['scoped_checks'][arm][scope] = dict(values=v,checks=check)
    (out/'diagnostics.json').write_text(json.dumps(report,allow_nan=False,indent=2))


if __name__=='__main__':
    run()
