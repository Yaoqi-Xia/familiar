"""007-M5 paired evaluation with predeclared whole-trajectory visibility cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_l as base
else:
    import score_l as base


OUT = base.paths.ROOT/'view_m5'
OLD = base.paths.ROOT/'local_m'/'pred'
ARMS = tuple('ABCDEFGH')
PAIRS = tuple(a+'-A' for a in ARMS[1:]) + ('F-D','D-B','F-G','C-B','H-B','E-B')
LEFT, RIGHT = (np.array([ARMS.index(key[j]) for key in PAIRS]) for j in (0,2))
LIMIT_L = 4.
EPSILON_L = 1.e-5
JUMP_PX = 20.


def cohorts(row):
    """Membership is fixed before reading estimates. Use the original contact, even after motion."""
    main = bool(row['inside'].all())
    product = main and row['target_in_frame'].all() and row['distance'].max()<=LIMIT_L+EPSILON_L
    return main,bool(product)


def measure(row, pred, old):
    if int(pred['seed'])!=row['seed'] or int(old['seed'])!=row['seed']:
        raise ValueError('Seed mismatch')
    xy = np.stack([pred[a] for a in ARMS],axis=1).astype(float)
    truth = row['virtual']
    for j,a in enumerate(ARMS):
        base.h.checks(xy[:,j],truth,a)
    original = old['M0']
    if original.shape!=truth.shape:
        raise ValueError('Incorrect archived M0 shape')
    replay = float(np.max(np.abs(xy[:,0]-original)))
    if not np.isfinite(replay) or replay>=.005:
        raise ValueError(f'A differs from 007-M M0 by {replay} px')
    error = xy-truth[:,None]
    desk = base.geo.project(row['inv'][:,None],xy)
    exact = base.geo.project(row['inv'],truth)
    main,product = cohorts(row)
    return dict(cluster=row['cluster'],kind=row['kind'],n=row['n'],main=main,product=product,
                safe=row['safe'].astype(bool),distance=row['distance'],replay=replay,
                px=base.geo.norm(error[1:]),step=base.geo.norm(np.diff(error,axis=0)),
                units=base.geo.norm(desk[1:]-exact[1:,None])/row['length_m'])


def bootstrap(totals, counts):
    """Reuse a single paired draw across arms. Reduce to scene sums before sampling."""
    k = len(counts)
    if not k:
        return {key:None for key in PAIRS}
    averages = totals.sum(0)/counts.sum()
    point = averages[:,LEFT]-averages[:,RIGHT]
    if k==1:
        lower = upper = point
    else:
        rng = np.random.default_rng(base.h.SEED)
        boot = np.empty((base.h.RESAMPLES,*point.shape))
        # A fixed block bounds peak memory regardless of the number of resamples.
        for start in range(0,len(boot),1024):
            part = boot[start:start+1024]
            draw = rng.integers(k,size=(len(part),k),dtype=np.int32)
            draw += np.arange(len(part),dtype=np.int32)[:,None]*k
            weights = np.bincount(draw.ravel(),minlength=draw.size).reshape(draw.shape)
            batch = np.einsum('ij,jka->ika',weights,totals)/(weights@counts)[:,None,None]
            part[:] = batch[:,:,LEFT]-batch[:,:,RIGHT]
        lower,upper = np.percentile(boot,[2.5,97.5],axis=0)
    result = {}
    def estimate(i,j):
        baseline = averages[i,RIGHT[j]]
        change = float(point[i,j])
        return dict(delta=change,ci95=[float(lower[i,j]),float(upper[i,j])],
                    reduction_pct=float(-100*change/baseline) if baseline else None)
    for j,key in enumerate(PAIRS):
        result[key] = dict(**estimate(0,j),step_px=estimate(1,j),mean_l=estimate(2,j),
                           clusters=k,steps=int(counts.sum()))
    return result


def contrasts(px, step, units, clusters):
    """Keep every retained trajectory sharing the same view in one cluster."""
    # First occurrence order reproduces the earlier 007-H draw sequence.
    keys, first, code = np.unique(clusters,return_index=True,return_inverse=True)
    order = np.argsort(first)
    counts = np.bincount(code,minlength=len(keys))
    def sums(values):
        return np.stack([np.bincount(code,weights=x,minlength=len(keys)) for x in values.T],axis=1)
    totals = np.stack([sums(values) for values in (px,step,units)],axis=1)
    return bootstrap(totals[order],counts[order])


def section(data, mask):
    px,units,step = [data[key][mask] for key in ('px','units','step')]
    clips = int(len(np.unique(data['clip'][mask])))
    cluster = data['cluster'][mask]
    end = data['end'][mask]
    result = dict(clips=clips,clusters=int(len(np.unique(cluster))),steps=len(px),
                  ends=int(end.sum()),contrasts=contrasts(px,step,units,cluster))
    for j,a in enumerate(ARMS):
        err,body,motion = px[:,j],units[:,j],step[:,j]
        result[a] = dict(mean=base.mean(err),median=float(np.median(err)) if len(err) else None,
                         p95=base.h.p95(err),mean_l=base.mean(body),p95_l=base.h.p95(body),
                         half_l=base.mean(body<=.5),step_px=base.mean(motion),
                         step_p95=base.h.p95(motion),jumps=int((motion>JUMP_PX).sum()),
                         end=base.mean(err[end]))
    return result


def summarize(rows):
    lengths = np.array([r['n'] for r in rows])
    def expand(key):
        return np.repeat([r[key] for r in rows],lengths)
    data = {k:np.concatenate([r[k] for r in rows]) for k in ('px','step','units')}
    data.update(clip=np.repeat(np.arange(len(rows)),lengths),cluster=expand('cluster'),
                end=np.zeros(lengths.sum(),bool))
    data['end'][lengths.cumsum()-1] = True
    main = expand('main')
    def subset(mask):
        return section(data,main&mask)
    result = dict(main=section(data,main),all=section(data,np.ones_like(main)),
                  product=subset(expand('product')),leaves=section(data,~main),
                  replay_max_component_px=max(r['replay'] for r in rows))
    safe = np.concatenate([r['safe'] for r in rows])
    clean = np.repeat([r['safe'].all() for r in rows],lengths)
    kind = expand('kind')
    asleep = kind=='sleep'
    dist = np.concatenate([r['distance'] for r in rows])
    by_kind = {str(name):subset(kind==name) for name in np.unique(kind)}
    by_distance = {str(lo):subset((dist>=lo)&(dist<hi))
                   for lo,hi in zip(base.BINS[:-1],base.BINS[1:],strict=True)}
    duration = {}
    for seconds in (30,60,120):
        selected = np.repeat(lengths==seconds*15,lengths)
        if selected.any():
            group = subset(selected)
            group.update(sleep=subset(selected&asleep),moving=subset(selected&~asleep))
            duration[str(seconds)] = group
    result['main'].update(feasible=subset(safe),clean=subset(clean),sleep=subset(asleep),
                          moving=subset(~asleep),by_kind=by_kind,by_net_distance_l=by_distance,
                          duration=duration)
    return result


def score_split(folder, split):
    rows = []
    for i in range(base.COUNTS[split]):
        file = base.paths.path(folder/split,i)
        try:
            with np.load(file) as pred, np.load(base.paths.path(OLD/split,i)) as old:
                rows.append(measure(base.scene(split,i),pred,old))
        except Exception as exc:
            raise ValueError(f'Cannot score {file}') from exc
    return summarize(rows)


def score(folder=OUT/'pred', splits=tuple(base.COUNTS)):
    if len(set(splits))!=len(splits):
        raise ValueError('Choose each split once')
    result = dict(arms=ARMS,splits=splits,offline_only=['E','H'],seed=base.h.SEED,
                  resamples=base.h.RESAMPLES,unit_px=base.geo.DISPLAY,
                  product_limit_l=LIMIT_L,epsilon_l=EPSILON_L,jump_px=JUMP_PX)
    for split in splits:
        result[split] = summary = score_split(folder,split)
        primary = summary['main']
        print(split,primary['clips'],'of',summary['all']['clips'],
              {a:primary[a]['mean'] for a in ARMS},flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=OUT/'pred')
    parser.add_argument('--splits',nargs='+',choices=tuple(base.COUNTS),default=tuple(base.COUNTS))
    parser.add_argument('--output',type=Path,default=OUT/'scores.json')
    args = parser.parse_args()
    report = score(args.folder,args.splits)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.output.with_suffix('.part.json')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(args.output)
