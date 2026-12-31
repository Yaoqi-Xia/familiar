"""Compare M6 replay paths on complete in-frame birth trajectories, in px and L."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_h as h, scale_i as geo, tracks_h as paths
else:
    import score_h as h, scale_i as geo, tracks_h as paths


OUT = paths.ROOT/'smooth_m6'
CORE = ('r6','r8','free')
ROUTES = ('r4',) + CORE + ('free_visible',)
SPLITS = ('val','test','fresh','unseen','long') + ROUTES
ARMS = ('A','W','B','C','D')
PAIRS = ('W-A','B-A','C-A','D-A','B-W','C-W','D-W','D-B','D-C')
EPSILON_L = 1.e-5
FPS = 15


def array(pred, key, shape, flag=False):
    value = np.asarray(pred[key])
    if value.shape!=shape or not np.isfinite(value).all():
        raise ValueError(f'Invalid {key}, expected finite values with shape {shape}')
    if flag and not np.isin(value,[0,1]).all():
        raise ValueError(f'Invalid flag in {key}')
    return value.astype(bool if flag else float,copy=False)


def measure(pred, index):
    n = len(pred['target'])-1
    if n<1:
        raise ValueError('Expected a click and at least one subsequent observation')
    birth = array(pred,'birth_inside',(n,),True)
    if not birth.all():
        return None
    target = array(pred,'target',(n+1,2))
    inv = array(pred,'inv',(n+1,3,3))
    size = float(pred['length_m'])
    distance = array(pred,'distance',(n,))
    if not np.isfinite(size) or size<=0 or (distance<0).any():
        raise ValueError('Invalid length or displacement')
    flags = {k:array(pred,k,(n,),True) for k in ('safe','inside','accept')}
    for key in ('physical','framed'):
        if key in pred:
            flags[key] = array(pred,key,(n,),True)
    tracks = []
    for arm in ARMS:
        p = np.asarray(pred[arm],float)
        h.checks(p,target,arm)
        tracks.append(p)
    prediction = np.stack(tracks,axis=1)
    residual = prediction-target[:,None]
    actual = geo.project(inv[1:],target[1:])
    estimated = geo.project(inv[1:,None],prediction[1:])
    return dict(index=index,seed=int(pred['seed']),cluster=int(pred['cluster']),
                kind=str(pred['kind']),distance=distance,n=n,**flags,
                px=geo.norm(residual[1:]),step=geo.norm(np.diff(residual,axis=0)),
                units=geo.norm(estimated-actual[:,None])/size)


def read(folder):
    """File numbers are original clip IDs. Do not renumber when a recording is absent."""
    records,excluded = {},[]
    files = sorted(folder.glob('group_*.npz'))
    if not files:
        raise FileNotFoundError(f'No replay archives in {folder}')
    for path in files:
        try:
            index = int(path.stem.removeprefix('group_'))
            if index in records or index in excluded:
                raise ValueError(f'Duplicate clip ID {index}')
            with np.load(path,allow_pickle=False) as pred:
                row = measure(pred,index)
            if row is None:
                excluded.append(index)
            else:
                records[index] = row
        except Exception as exc:
            raise ValueError(f'Could not score {path}') from exc
    return records,excluded


def effect(rows, left, right):
    """Resample paired camera clusters with the original 007-H bootstrap."""
    result = {}
    for key in ('px','step'):
        x = [v[key][:,left] for v in rows]
        y = [v[key][:,right] for v in rows]
        estimate = h.paired(rows,x,y)
        if estimate is None:
            return None
        baseline = h.average(np.concatenate(y))
        estimate['reduction_pct'] = -100*estimate['delta']/baseline if baseline else None
        if key=='px':
            result.update(estimate)
        else:
            result['step_px'] = estimate
    return result


def masks(row):
    """A return event occurs on entry into zero net displacement after leaving it."""
    near = row['distance']<=EPSILON_L
    was_near = np.r_[True,near[:-1]]
    accepted = row['accept']
    previous = np.r_[False,accepted[:-1]]
    return dict(returns=near&~was_near,return_hold=near&np.maximum.accumulate(~near),
                switch=accepted!=previous,non_switch=accepted==previous,
                enter=accepted&~previous,leave=previous&~accepted)


def collect(rows):
    n = np.array([r['n'] for r in rows],dtype=int)
    data = {k:np.concatenate([r[k] for r in rows]) for k in
            ('px','step','units','distance','inside','safe','accept')}
    flags = [masks(r) for r in rows]
    data.update({k:np.concatenate([f[k] for f in flags]) for k in flags[0]})
    for key in ('index','cluster','kind','n'):
        data[key] = np.repeat([r[key] for r in rows],n)
    data['end'] = np.zeros(n.sum(),bool)
    data['end'][n.cumsum()-1] = True
    return data


def section(data, mask):
    """Use post-click steps as the denominator, including every fallback.

    Compute displacement error before masking. Only an actual final frame may
    contribute to an endpoint average, including in a distance or switch bin.
    """
    index = data['index'][mask]
    end = data['end'][mask]
    result = dict(clips=len(np.unique(index)),clusters=len(np.unique(data['cluster'][mask])),
                  steps=len(index),ends=int(end.sum()),accepted=int(data['accept'][mask].sum()))
    px,units,step = [data[key][mask] for key in ('px','units','step')]
    for j,a in enumerate(ARMS):
        e,u,v = px[:,j],units[:,j],step[:,j]
        result[a] = dict(mean=h.average(e),p95=h.p95(e),median=float(np.median(e)) if len(e) else None,
                         mean_l=h.average(u),p95_l=h.p95(u),half_l=h.average(u<=.5),
                         step_px=h.average(v),step_p95=h.p95(v),jumps=int((v>20.).sum()),
                         jumps10=int((v>10.).sum()),jumps5=int((v>5.).sum()),
                         jump_clips=len(np.unique(index[v>20.])),
                         max_step=float(v.max()) if len(v) else None,end=h.average(e[end]))
    return result


def summarize(rows):
    if not rows:
        return dict(main=dict(clips=0,clusters=0,steps=0,ends=0,accepted=0,contrasts={}))
    data = collect(rows)
    main = section(data,np.ones(len(data['end']),bool))
    main['contrasts'] = {key:effect(rows,ARMS.index(key[0]),ARMS.index(key[2])) for key in PAIRS}
    result = dict(main=main)
    for name in ('inside','safe','returns','return_hold','switch','non_switch','enter','leave'):
        result[name] = section(data,data[name])
    for name in ('physical','framed'):
        if any(name in r for r in rows):
            if not all(name in r for r in rows):
                raise ValueError(f'Partial coverage for {name}')
            result[name] = section(data,np.concatenate([r[name] for r in rows]))
    result['outside'] = section(data,~data['inside'])
    sleeping = data['kind']=='sleep'
    result['sleep'] = section(data,sleeping)
    result['moving'] = section(data,~sleeping)
    distance = data['distance']
    limits = np.array([0.,4.,6.,8.])+EPSILON_L
    bins = np.searchsorted(limits,distance,side='left')
    result['distance'] = {name:section(data,bins==i)
                          for i,name in enumerate(('0','0-4','4-6','6-8','8+'))}
    result['duration'] = {}
    for sec in (30,60,120):
        select = data['n']==sec*FPS
        if select.any():
            block = section(data,select)
            block.update(sleep=section(data,select&sleeping),
                         moving=section(data,select&~sleeping))
            result['duration'][str(sec)] = block
    return result


def paired_routes(records, summaries, routes):
    """Match only on the original long-clip IDs. Reuse full summaries where possible."""
    common = sorted(set.intersection(*(set(records[k]) for k in routes)))
    report = dict(ids=common,routes=routes,excluded={})
    for i in common:
        if len({(records[k][i]['n'],records[k][i]['cluster']) for k in routes})!=1:
            raise ValueError(f'Inconsistent duration or camera cluster for shared clip {i}')
    for k in routes:
        dropped = sorted(set(records[k])-set(common))
        report['excluded'][k] = dropped
        if not dropped:
            report[k] = {name:value for name,value in summaries[k].items()
                         if name not in ('ids','excluded_birth')}
        else:
            report[k] = summarize([records[k][i] for i in common])
    return report


def score(folder=OUT/'pred',splits=None):
    if splits is None:
        splits = tuple(k for k in SPLITS if (folder/k).is_dir())
    if not splits or len(splits)!=len(set(splits)):
        raise ValueError('Select at least one available split and use each only once')
    result = dict(splits=splits,arms=ARMS,seed=h.SEED,resamples=h.RESAMPLES,
                  fps=FPS,epsilon_l=EPSILON_L,jump_thresholds_px=[5,10,20])
    records = {}
    for split in splits:
        clips,excluded = read(folder/split)
        rows = [clips[i] for i in sorted(clips)]
        report = summarize(rows)
        report.update(ids=sorted(clips),excluded_birth=excluded)
        result[split] = report
        if split in ROUTES:
            records[split] = clips
        m = report['main']
        print(split,m['clips'],'clips',m['steps'],'steps',
              {a:round(m[a]['mean'],4) for a in ARMS} if rows else {},flush=True)
    routes = tuple(k for k in ROUTES if k in records)
    if len(routes)>1:
        result['paired'] = paired_routes(records,result,routes)
        if routes!=CORE and all(k in records for k in CORE):
            result['paired_core'] = paired_routes(records,result,CORE)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=OUT/'pred')
    parser.add_argument('--splits',nargs='+',choices=SPLITS)
    parser.add_argument('--output',type=Path,default=OUT/'scores.json')
    args = parser.parse_args()
    summary = score(args.folder,args.splits)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.output.with_suffix('.part.json')
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(args.output)
