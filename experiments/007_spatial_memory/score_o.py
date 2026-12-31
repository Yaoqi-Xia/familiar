"""Summarize 007-O5. Run python -B -m experiments.007_spatial_memory.score_o [--partial].

Reads only numeric 150-step benchmark episodes. No inference or camera access.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o'
CASES = ('plane','single','gap','levels','edge','dynamic','camera','hard')
ARMS = ('N','O','depth','oracle')
TOTAL = 32*len(CASES)


def ratio(a,b):
    return a/b if b else None


def quantiles(values):
    if not values:
        return dict(n=0,median=None,p95=None)
    med,p95 = np.percentile(values,[50,95])
    return dict(n=len(values),median=float(med),p95=float(p95))


def rate(count,total):
    """Wilson interval on whole-scene outcomes only."""
    p = ratio(count,total)
    result = dict(count=count,total=total,rate=p,wilson95=None)
    if total:
        z = 1.95996398454
        midpoint = p+z*z/(2*total)
        half = z*math.sqrt((p*(1-p)+z*z/(4*total))/total)
        result['wilson95'] = [max(0.,(midpoint-half)/(1+z*z/total)),
                              min(1.,(midpoint+half)/(1+z*z/total))]
    return result


def timing(rows,key,deadline):
    """Censored outcomes cannot turn an observed-only P95 into a pass."""
    samples = [item[key] for item in rows if item[key] is not None]
    observed = quantiles(samples)
    rank = math.ceil(.95*len(rows))
    q = sorted(samples)[rank-1] if 0<rank<=len(samples) else None
    return dict(observed_seconds=observed,missed=len(rows)-len(samples),
                all_scene_p95_seconds=q,deadline_seconds=deadline,
                within_deadline=rate(sum(x<=deadline for x in samples),len(rows)))


def arm_summary(rows,name):
    arms = [row['arms'][name] for row in rows]
    goals = [r['arms'][name] for r in rows if r['case']!='edge']
    routes = dict(
        moved=rate(sum(a['moved'] for a in arms),len(arms)),
        no_motion=sum(not a['moved'] for a in arms),
        collision=rate(sum(a['hit'] for a in arms),len(arms)),
        collision_frame_rate=ratio(sum(a['collision_frames'] for a in arms),sum(r['steps'] for r in rows)),
        edge=rate(sum(a['edge'] for a in arms),len(arms)),
        reached=rate(sum(a['reached'] for a in goals),len(goals)),
        success=rate(sum(a['success'] and a['moved'] for a in goals),len(goals)),
        max_x_l=quantiles([a['max_x'] for a in arms]))
    if name=='N':
        return dict(routes=routes)
    counts,reasons = Counter(),Counter()
    for a in arms:
        counts.update(a['counts'])
        reasons.update(a['reason'])
    metrics = {
        metric:ratio(counts[n],counts[d]) for metric,n,d in (
            ('plane_iou','plane_hit','plane_union'),
            ('valid_rate','valid','maps'),('usable_rate','usable','maps'),
            ('walk_precision','walk_hit','walk_pred'),('walk_recall','walk_hit','walk_true'),
            ('edge_false_free','off_wrong','off_true'),
            ('high_recall','high_hit','high_true'),('low_recall','low_hit','low_true'))}
    for metric,key in [('angle_deg','angle'),('height_l','height'),('replay_jitter_l','jitter')]:
        metrics[metric] = quantiles([v for a in arms for v in a['values'][key]])
    # The benchmark stores per-episode counts. Bound the first fit without
    # treating a successful fit at a later time as an accepted initial fit.
    metrics['first_fit_lower'] = ratio(sum(a['counts']['valid']==a['counts']['maps']
                                           for a in arms),len(arms))
    metrics['first_fit_upper'] = ratio(sum(a['counts']['valid']>0 for a in arms),len(arms))
    events = [r['arms'][name] for r in rows if r['case']=='dynamic']
    return dict(routes=routes,counts=dict(counts),metrics=metrics,reasons=dict(reasons),
                detection=timing(events,'detected',.5),reopening=timing(events,'reopened',1.5))


def summarize(rows):
    quality = Counter()
    for r in rows:
        quality.update(r['quality'])
    return dict(scenes=len(rows),steps=sum(r['steps'] for r in rows),quality=dict(quality),
                tracking_available=ratio(quality['good']+quality['fair'],sum(quality.values())),
                forward_ms=quantiles([v for r in rows for v in r['forward_ms']]),
                arms={name:arm_summary(rows,name) for name in ARMS})


def paired(rows,name):
    pairs = [(r['arms']['O'],r['arms'][name]) for r in rows if r['case']!='edge']
    def success(item):
        return bool(item['moved'] and item['success'])
    diff = [int(success(o))-int(success(b)) for o,b in pairs]
    return dict(goals=len(pairs),O_only=diff.count(1),comparison_only=diff.count(-1),
                both=sum(success(o) and success(b) for o,b in pairs),
                neither=sum(not success(o) and not success(b) for o,b in pairs),
                O_minus_comparison=ratio(sum(diff),len(diff)))


def gates(overall,groups):
    """Simulation thresholds only. Empty denominators always stay insufficient."""
    gates = {}
    def add(name,value,op,target):
        status = 'insufficient'
        if value is not None:
            ok = {'<=':value<=target,'<':value<target,'>=':value>=target}[op]
            status = 'pass' if ok else 'fail'
        gates[name] = dict(value=value,op=op,threshold=target,status=status)

    o = overall['arms']['O']
    m = o['metrics']
    lower,upper = m['first_fit_lower'],m['first_fit_upper']
    first = None
    if lower is not None:
        first = lower if lower>=.95 else upper if upper<.95 else None
    add('initial_plane_fit_bounds',first,'>=',.95)
    add('plane_iou',m['plane_iou'],'>=',.85)
    add('plane_angle_deg',m['angle_deg']['median'],'<=',8.)
    add('height_l',m['height_l']['median'],'<=',.1)
    add('replay_jitter_l',m['replay_jitter_l']['p95'],'<=',.15)
    add('high_recall',m['high_recall'],'>=',.95)
    add('low_recall',m['low_recall'],'>=',.85)
    add('walk_precision',m['walk_precision'],'>=',.95)
    add('walk_recall',m['walk_recall'],'>=',.8)
    add('edge_false_free',m['edge_false_free'],'<=',.02)
    for k in ('detection','reopening'):
        add(k+'_deadline_fraction',o[k]['within_deadline']['rate'],'>=',.95)
    add('collision_scene_rate',o['routes']['collision']['rate'],'<',.02)
    add('edge_scene_rate',o['routes']['edge']['rate'],'<=',0.)
    for case,threshold in (('single',.85),('plane',.95)):
        add(case+'_success',groups[case]['arms']['O']['routes']['success']['rate'],'>=',threshold)
    return gates

def report(rows,partial=False):
    ids = set()
    for r in rows:
        i = r['index']
        if (i in ids or not 0<=i<TOTAL or r['case']!=CASES[i//32] or
            r['seed']!=907000+i or r['steps']!=150 or sum(r['quality'].values())!=150 or
            set(r['arms'])!=set(ARMS)):
            raise ValueError(f'Unexpected or duplicate main episode {i}')
        for name in ARMS[1:]:
            c = r['arms'][name]['counts']
            if not 0<=c['usable']<=c['valid']<=c['maps']==30:
                raise ValueError(f'Invalid map count in {name} episode {i}')
        ids.add(i)
    if len(ids)!=TOTAL and not partial:
        raise ValueError(f'Incomplete benchmark, found {len(ids)} / {TOTAL}. Use --partial for an interim report.')
    overall = summarize(rows)
    groups = {key:summarize([r for r in rows if r['case']==key]) for key in CASES}
    for parity,kind in enumerate(('wide','narrow')):
        groups['gap_'+kind] = summarize([r for r in rows if r['case']=='gap' and r['index']%2==parity])
    checks = gates(overall,groups)
    status = 'interim' if partial else ('fail' if any(g['status']=='fail' for g in checks.values()) else
             'insufficient' if any(g['status']=='insufficient' for g in checks.values()) else 'pass')
    return dict(status=status,partial=partial,missing=sorted(set(range(TOTAL))-ids),
                overall=overall,groups=groups,paired={k:paired(rows,k) for k in ('N','depth','oracle')},
                gates=checks,caveats=[
        'Simulated RGB only. Gate statuses in partial reports are provisional. No camera or wall-clock gates.',
        'All rates are fractions. Wilson intervals use whole episodes as trials and are descriptive for these synthetic cases.',
        'Non-edge route success requires movement beyond 0.1 L, arrival within 0.05 L and no collision or edge event anywhere in the episode. No-motion trials remain failures.',
        'Edge goals lie beyond the desk. Their 32 scenes remain in safety denominators and are excluded from arrival rates. Gap subgroups overlap the gap group.',
        'N executes unguarded 007N actions. O uses frozen MoGe. Depth uses exact depth and intrinsics with estimated alignment. Oracle also uses exact alignment at map updates and good tracking.',
        'The common M6-D tracker follows a prescribed unblocked probe. Tracking availability is the fraction of good or fair frames. There are no calibrated confidence probabilities.',
        'Spatial ratios pool counts. Support IoU samples visible pixels every fourth row and column. Grid scores use cells within 8 L projecting into frame, including occluded support. Arms visit different positions.',
        'Usable means an accepted plane and nonempty connected walkability. Per-episode counts bound initial fit success without directly measuring correctness of the first fit.',
        'Angle and height distributions use valid map updates. Height uses the median absolute error per update on finite ground pixels. These conditional errors omit unavailable estimates.',
        'Jitter is P95 of per-update P95 changes on visible support outside camera-motion scenes. Identical RGB reuses inference, so this tests replay consistency only.',
        'Forward timings include cold inference on unique source frames. The map is sampled at 3 Hz in simulated time. Event timing excludes real inference, transport and rendering.',
        'Detection tests occupied object center during presence. Reopening tests walkable center after removal following detection. Both include missed episodes in deadline denominators. Preexisting false occupancy may appear as immediate detection.',
        'First-fit and other simulation checks do not establish transfer, long-duration stability, skin independence or real-world safety.'
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    opt = parser.parse_args()
    rows = []
    for f in sorted((OUT/'main').glob('*.json')):
        try:
            row = json.loads(f.read_text(encoding='utf8'))
        except json.JSONDecodeError:
            if opt.partial:
                continue
            raise
        if f.stem!=f"{row['index']:03d}":
            raise ValueError(f'Filename and index disagree at {f}')
        rows.append(row)
    data = report(rows,opt.partial)
    if not opt.partial and (OUT/'first.json').exists():
        first = json.loads((OUT/'first.json').read_text(encoding='utf8'))
        if sorted(c['index'] for c in first['clips'])!=list(range(TOTAL)):
            raise ValueError('Missing first-view observations')
        data['first_view'] = first['all']
        fit = data['first_view']['valid_rate']
        data['gates'].pop('initial_plane_fit_bounds')
        data['gates']['first_plane_accepted'] = dict(value=fit,op='>=',threshold=.95,
            status='pass' if fit>=.95 else 'fail')
        data['caveats'].append('first.json measures direct fit acceptance at known clear seeds, not the correctness of support selection.')
        if fit<.95:
            data['status'] = 'fail'
    path = OUT/('partial.json' if opt.partial else 'scores.json')
    payload = json.dumps(data,indent=2,allow_nan=False)
    path.write_text(payload,encoding='utf8')
    print(path,len(rows),'episodes',data['status'])
    for name,a in data['overall']['arms'].items():
        r = a['routes']
        print(name,'success',r['success']['count'],'/',r['success']['total'],'hits',r['collision']['count'],
              'edge',r['edge']['count'],'no motion',r['no_motion'])
    print('O gates',json.dumps({k:g['status'] for k,g in data['gates'].items()}))


if __name__=='__main__':
    main()
