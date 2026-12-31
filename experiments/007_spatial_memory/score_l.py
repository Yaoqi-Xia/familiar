"""Compare locked P0-P4 estimates against the same virtual 007-I routes."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import scale_i as geo, score_h as h, score_i, tracks_h as paths
else:
    import scale_i as geo, score_h as h, score_i, tracks_h as paths


OUT = paths.ROOT / "perspective_l"
COUNTS = dict(val=128, test=256, unseen=32, long=48, fresh=128)
ARMS = ("P0", "P1", "P2", "P3", "P4")
BINS = score_i.BINS
mean = h.average


def scene(split, i):
    """Only the evaluator may read the motion labels, camera and clearance masks."""
    fresh = split == 'fresh'
    path = (paths.path(paths.ROOT/'composite_j'/'data'/'fresh', i)
            if fresh else paths.source(split, i))
    with np.load(path) as source:
        seed, pair = int(source['seed']), int(source['pair'])
        if fresh and seed != 898000 + i:
            raise ValueError('Unexpected J seed')
        if not np.isclose(200*source['radius_m'], geo.NOMINAL) or int(source['fps']) != 15:
            raise ValueError(f'Unexpected size or frame rate in {path}')
        H, world = source['H'], source['world']
        row = geo.labels(H, world, pair >= 0)
        np.testing.assert_allclose(row['truth'], source['xy'], rtol=0, atol=.0001)
        np.testing.assert_allclose(source['actions'], np.diff(world,axis=0)*100, rtol=0, atol=.000002)
        origin = source['anchor'][1:]
        row.update(cluster=pair if pair>=0 else -1-i, kind=str(source['kind']), seed=seed,
                   exit=((origin<0) | (origin>[639.,359.])).any(-1), inv=np.linalg.inv(H),
                   n=len(world)-1, displacement=(world[1:] - world[0])/(geo.NOMINAL*.01))
    row['inside'] = ~row['exit']
    current = row['virtual'][1:]
    row['target_in_frame'] = ((current>=0) & (current<=[639.,359.])).all(-1)
    row['distance'] = geo.norm(row['displacement'])
    # Apply identical motion to the original view, removing all registration errors.
    row['coeff'] = row['oracle'] * (row['length_m'] * 100)
    row['static'] = first_view(row['coeff'], row)
    row['in_view'] = ((row['static']>=0) & (row['static']<=[639.,359.])).all(-1)
    clearance = (OUT if fresh else score_i.OUT)/'clearance'/split
    with np.load(paths.path(clearance, i)) as audit:
        np.testing.assert_allclose(row['virtual'], audit['virtual'], atol=1.e-6, rtol=0)
        row['safe'] = audit['safe'][1:]
        if pair >= 0:
            np.testing.assert_allclose(row['paired'], audit['paired'], atol=1.e-6, rtol=0)
            row['paired_ok'] = bool(audit['paired_safe'].all())
    return row


def first_view(m, row):
    transform = geo.projection(m)
    pos = geo.project(np.linalg.inv(transform), row['virtual'][0])
    return geo.project(transform, pos + row['displacement'])


def initial(row, m):
    if m.shape != (6,) or not np.isfinite(m).all():
        raise ValueError('Expected six finite projection coefficients in length units')
    target = row['coeff']

    def angle(a,b):
        return float(abs(np.degrees(np.arctan2(a[0]*b[1]-a[1]*b[0],a@b))))

    return dict(center_px_per_l=geo.center_scale(m),
                x_deg=angle(m[:2],target[:2]), y_deg=angle(m[3:5],target[3:5]),
                perspective_l=float(geo.norm((m-target)[[2,5]])),
                pixel=geo.norm(first_view(m,row)-row['static']))


def measurement(row, pred, key):
    p = np.asarray(pred[key], float)
    target = row['virtual']
    h.checks(p,target,key)
    e = p-target
    desk = (geo.project(row['inv'],p)-geo.project(row['inv'],target))/row['length_m']
    result = dict(px=geo.norm(e[1:]), lengths=geo.norm(desk[1:]),
                  step=geo.norm(np.diff(e,axis=0)))
    if row['cluster'] >= 0:
        path = np.asarray(pred[key+'_paired'],float)
        h.checks(path,row['paired'],key+'_paired')
        result['end'] = path[-1]
    if not key.endswith('_raw'):
        size = pred[key+'_size']
        if (size.shape != (len(p),) or (size <= 0).any() or not np.isfinite(size).all()):
            raise ValueError(f'Invalid diameter for {key}')
        result.update(size_error=abs(size[1:]/row['virtual_size'][1:]-1.),
                      geo=initial(row,np.asarray(pred[key+'_m'],float)))
    return result


def matched(rows, items):
    groups = {}
    for r, m in zip(rows,items,strict=True):
        if r['cluster']>=0:
            groups.setdefault(r['cluster'],[]).append((r,m))
    result = []
    for key, group in groups.items():
        if len(group) != 3:
            raise ValueError(f'Incomplete triple {key}')
        target = np.stack([r['paired'][-1] for r,_ in group])
        if score_i.spread(target) > .001:
            raise ValueError('Adjusted routes do not share an endpoint')
        pts = np.stack([m['end'] for _,m in group])
        safe = (all(r['paired_ok'] for r,_ in group)
                if 'paired_ok' in group[0][0] else None)
        result.append(dict(cluster=key, spread=score_i.spread(pts),
                           miss=mean(geo.norm(pts-target)), feasible=safe))
    return result


def bins(px, lengths, distance, displacement, outside):
    """Measure net travel from placement in L. Heading bins use the true desk axes."""
    def pack(mask):
        return dict(n=int(mask.sum()), mean=mean(px[mask]), mean_l=mean(lengths[mask]),
                    inside=mean(px[mask&~outside]))
    ranges = {str(lo):pack((distance>=lo)&(distance<hi))
              for lo,hi in zip(BINS[:-1],BINS[1:],strict=True)}
    theta = np.degrees(np.arctan2(displacement[:,1],displacement[:,0]))
    heading = np.floor((theta+22.5)/45).astype(int)%8
    angles = {str(j*45):pack((heading==j)&(distance>=1)) for j in range(8)}
    return dict(by_net_distance_l=ranges, by_heading_deg=angles)


def summarize(rows, items):
    def pack(key):
        return np.concatenate([m[key] for m in items])
    def column(key):
        return np.concatenate([r[key] for r in rows])
    px, lengths, step = pack('px'),pack('lengths'),pack('step')
    outside, inside = column('exit'),column('inside')
    visible = column('target_in_frame')
    clicks = matched(rows,items)
    goals = np.array([m['px'][-1] for m in items])
    kind = np.array([r['kind'] for r in rows])
    n = np.array([r['n'] for r in rows])
    result = dict(clips=len(rows),steps=len(px),clusters=len(set(r['cluster'] for r in rows)),
                  mean=mean(px),p95=h.p95(px),median=float(np.median(px)),mean_l=mean(lengths),
                  p95_l=h.p95(lengths),half_l=mean(lengths<=.5),step_px=mean(step),
                  exit=mean(px[outside]),exit_l=mean(lengths[outside]),exit_n=int(outside.sum()),
                  exit_half=mean(lengths[outside]<=.5),inside=mean(px[inside]),
                  target_in_frame_n=int(visible.sum()),target_in_frame=mean(px[visible]),
                  target_in_frame_exit_n=int((visible&outside).sum()),
                  target_in_frame_exit=mean(px[visible&outside]),
                  matched=mean([c['spread'] for c in clicks]),
                  matched_miss=mean([c['miss'] for c in clicks]),groups=clicks,triples=len(clicks),
                  loop_end=mean(goals[kind=='loop']),duration={},
                  **bins(px,lengths,column('distance'),column('displacement'),outside))
    for seconds in (30,60,120):
        at = n==seconds*15
        if at.any():
            asleep = at & (kind=='sleep')
            result['duration'][str(seconds)] = dict(mean=mean(px[np.repeat(at,n)]),
                sleep_end=mean(goals[asleep]),sleep=mean(px[np.repeat(asleep,n)]),
                sleep_clips=int(asleep.sum()),loop_end=mean(goals[at & (kind=='loop')]))
    if 'safe' in rows[0]:
        safe = column('safe')
        complete = np.repeat([r['safe'].all() for r in rows],n)
        result.update(feasible_steps=int(safe.sum()), feasible=mean(px[safe]),
                      feasible_l=mean(lengths[safe]),feasible_exit=mean(px[safe&outside]),
                      clean_clips=mean(px[complete]),
                      feasible_matched=mean([t['spread'] for t in clicks if t['feasible']]))
    if 'size_error' in items[0]:
        size = pack('size_error')
        first = [item['geo'] for item in items]
        stats = {k:mean([f[k] for f in first]) for k in first[0] if k != 'pixel'}
        keep = column('in_view')
        e = np.concatenate([f['pixel'] for f in first])[keep]
        stats.update(first_mean=mean(e),first_p95=h.p95(e),first_n=len(e))
        result.update(geometry=stats,size_mape=mean(size),size_p95=h.p95(size),
                      size_ok=mean(size<.10))
    return result


def compare(rows, left, right):
    """Whole-trajectory paired resampling with matched cameras as single clusters."""
    a = [m['px'] for m in left]
    b = [m['px'] for m in right]
    result = h.paired(rows,a,b)
    baseline = mean(np.concatenate(b))
    result['reduction_pct'] = -100*result['delta']/baseline if baseline else None
    for name in ('exit','inside','safe','target_in_frame'):
        if name in rows[0]:
            result[name] = h.paired(rows,a,b,name)
    result['mean_l'] = h.paired(rows,[m['lengths'] for m in left],[m['lengths'] for m in right])
    if 'geo' in left[0] and 'geo' in right[0]:
        result['first_mean'] = h.paired(rows,[m['geo']['pixel'] for m in left],
                                        [m['geo']['pixel'] for m in right],'in_view')
    for name,k in (('loop_end','loop'),('sleep120','sleep')):
        ix = [i for i,r in enumerate(rows) if r['kind']==k and (k=='loop' or r['n']==1800)]
        if ix:
            result[name] = h.paired([rows[i] for i in ix], [a[i][-1:] for i in ix],
                                    [b[i][-1:] for i in ix])
    x, y = matched(rows,left),matched(rows,right)
    if x:
        for name,key in (('matched','spread'),('matched_miss','miss')):
            result[name] = h.paired(x,np.array([t[key] for t in x])[:,None],
                                     np.array([t[key] for t in y])[:,None])
    return result


def score_split(folder, split, arms):
    rows = []
    streams = {key:[] for a in arms for key in (a,a+'_raw')}
    check = {}
    coverage = {a:dict(fallback_clips=0, invalid_steps=0) for a in arms if a in ('P3','P4')}
    for i in range(COUNTS[split]):
        row = scene(split,i)
        file = paths.path(folder/split,i)
        with np.load(file) as pred:
            if 'seed' in pred and int(pred['seed']) != row['seed']:
                raise ValueError(f'Unexpected seed in {file}')
            for key,items in streams.items():
                items.append(measurement(row,pred,key))
            for arm,stats in coverage.items():
                stats['fallback_clips'] += int(pred[arm+'_fallback'])
                stats['invalid_steps'] += int(pred[arm+'_invalid'])
            if split != 'fresh':
                with np.load(paths.path(score_i.OUT/'pred'/split,i)) as old:
                    for name,k in [('P1','H3_I4'),('P0','H3_I0'),
                                   ('P1_paired','H3_paired'),('P0_paired','H3_fixed')]:
                        if name in pred and k in old:
                            diff = np.abs(pred[name]-old[k])
                            check[name] = max(check.get(name,0.),float(diff.max()))
        rows.append(row)
    summary = {a:summarize(rows,streams[a]) for a in arms}
    for arm,stats in coverage.items():
        summary[arm].update(stats)
    raw = {a:summarize(rows,streams[a+'_raw']) for a in arms}
    def contrasts(suffix):
        return {a+'-P1':compare(rows,streams[a+suffix],streams['P1'+suffix])
                for a in arms if a not in ('P0','P1')} | (
                {'P1-P0':compare(rows,streams['P1'+suffix],streams['P0'+suffix])}
                if 'P0' in arms else {})
    effect = {a:compare(rows,streams[a],streams[a+'_raw']) for a in arms}
    return summary,raw,contrasts(''),contrasts('_raw'),effect,check


def score(folder=OUT/'pred', splits=tuple(COUNTS), arms=ARMS):
    if 'P1' not in arms or len(set(arms))!=len(arms) or len(set(splits))!=len(splits):
        raise ValueError('Include P1 and choose each arm and split once')
    result = dict(arms=arms, splits=splits, resamples=h.RESAMPLES, seed=h.SEED,
                  unit_px=geo.DISPLAY, raw={},contrasts={},raw_contrasts={},
                  correction_effect={},replay_max_component_px={})
    for split in splits:
        out = score_split(folder,split,arms)
        (result[split],result['raw'][split],result['contrasts'][split],
         result['raw_contrasts'][split],result['correction_effect'][split],
         result['replay_max_component_px'][split]) = out
        print(split,{a:round(res['mean'],4) for a,res in result[split].items()},
              'replay',out[-1],flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=OUT/'pred')
    p.add_argument('--splits',nargs='+',choices=tuple(COUNTS),default=tuple(COUNTS))
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--output',type=Path,default=OUT/'scores.json')
    args = p.parse_args()
    result = score(args.folder,args.splits,args.arms)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp = args.output.with_suffix('.part.json')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(args.output)
