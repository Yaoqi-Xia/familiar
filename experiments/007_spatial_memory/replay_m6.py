"""007-M6 frozen replay. The camera sees the same empty desk for every paired route."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

if __package__:
    from . import agent_h, base_m, scale_i as geo, score_l, smooth_m6, tracks_h, view_m5
else:
    import agent_h, base_m, scale_i as geo, score_l, smooth_m6, tracks_h, view_m5


OUT = tracks_h.ROOT/'smooth_m6'
OLD = view_m5.OUT
ORIGINAL = ('long','test','fresh','val','unseen')
ADDED = ('r4','r6','r8','free','free_visible')
path = tracks_h.path


def project_route(m,scale,click,commands,chart):
    """Use the same guarded placement and body-length units as the batch-one M0 runtime."""
    native = torch.as_tensor(m/scale,dtype=torch.float32)
    contact = agent_h.local_position(torch.as_tensor(click,dtype=torch.float32),native)
    start = contact.numpy().astype(float)/scale
    travel = np.cumsum(np.asarray(commands,float),axis=0)
    if travel.shape!=(len(chart),2) or not np.isfinite(travel).all():
        raise ValueError('Invalid internal actions')
    pos = start+np.vstack([np.zeros(2),travel])
    p = pos[1:]@m.reshape(2,3)
    first = geo.CENTER+p[:,:2]/np.maximum(.20,1.+p[:,2:])
    raw = view_m5.transform(chart,first)
    maps = np.concatenate([np.eye(3)[None],chart])@geo.projection(m)
    size = geo.local_scale(maps,pos)
    return first,raw,size


def predict(split,i):
    """No ground truth or visibility masks are used to generate the estimates."""
    camera = 'long' if split in ADDED else split
    with np.load(path(base_m.OUT/'base'/camera,i)) as old, np.load(
            path(OLD/'wide'/camera,i)) as refs:
        seed = int(old['seed'])
        if int(refs['seed'])!=seed:
            raise ValueError('Mismatched references')
        chart = old['chart'].astype(float)
        wide,ok = refs['wide'],refs['wide_ok']
        old_xy = old['M0'].astype(float)
        click = old_xy[0]
        if split in ADDED:
            with np.load(path(OUT/'routes'/split,i)) as route, np.load(
                    path(OLD/'maps'/'long',i)) as maps:
                if seed!=int(route['seed']) or int(maps['seed'])!=seed:
                    raise ValueError('Mismatched new movement')
                first,raw,size = project_route(maps['m'][0],float(maps['scale']),click,
                                             route['commands'],chart)
        else:
            first,raw,size = old['first'][1:].astype(float),old_xy[1:],old['M0_size']
    w = raw.copy()
    w[ok] = view_m5.transform(wide[ok],first[ok])
    out = smooth_m6.compare(first,raw,chart,wide,ok)
    out.update(A=raw,W=w,accept=ok,size=size,seed=seed)
    for key in 'AWBCD':
        out[key] = np.vstack([click,out[key]])
        if not np.isfinite(out[key]).all() or out[key].shape!=old_xy.shape:
            raise ValueError(f'Bad prediction {key}')
    for key in 'BCD':
        correction = out[key]-out['A']
        if geo.norm(np.diff(correction,axis=0)).max()>smooth_m6.MAX_UPDATE+1.e-8:
            raise ValueError('Unbounded switch')
    return out


def evaluate(split,i,row):
    pred = predict(split,i)
    if pred['seed']!=row['seed'] or not row['inside'].all():
        raise ValueError('Unexpected placement cohort')
    n = row['n']
    pred.update(inv=row['inv'],length_m=row['length_m'],birth_inside=row['inside'],
                cluster=row['cluster'],kind=row['kind'])
    if split in ADDED:
        with np.load(path(OUT/'routes'/split,i)) as z:
            pred.update({k:z[k] for k in ('distance','target','safe','inside','physical','framed')})
            travel = z['commands'].astype(float).cumsum(0)
        np.testing.assert_allclose(pred['distance'],geo.norm(travel),rtol=0,atol=.001)
        home = geo.project(row['inv'][0],row['virtual'][0])
        exact = geo.project(np.linalg.inv(row['inv'][1:]),home+travel*row['length_m'])
        np.testing.assert_allclose(pred['target'][1:],exact,rtol=0,atol=.005)
        xy = pred['target'][1:]
        np.testing.assert_array_equal(pred['inside'],((xy>=0)&(xy<=[639.,359.])).all(-1))
        pred['kind'] = split
    else:
        pred.update(target=row['virtual'],distance=row['distance'],safe=row['safe'],
                    inside=row['target_in_frame'])
    if pred['target'].shape!=(n+1,2) or geo.norm(pred['target'][0]-pred['A'][0])>.001:
        raise ValueError('Target stream mismatch')
    tracks_h.save(path(OUT/'pred'/split,i),**pred)
    result = [n,int(pred['accept'].sum()),int(pred['confirmed'].sum())]
    for k in 'AWBCD':
        err = pred[k]-pred['target']
        result.extend([float(geo.norm(err[1:]).sum()),int((geo.norm(np.diff(err,axis=0))>20).sum())])
    return np.array(result)


def fingerprint():
    sources = [Path(__file__),Path(smooth_m6.__file__)]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def run(splits):
    out = OUT/'audit'
    out.mkdir(parents=True,exist_ok=True)
    old_scores = json.loads((OLD/'wide.json').read_text())
    for split in splits:
        camera = 'long' if split in ADDED else split
        if split in ADDED:
            ids = [int(p.stem.split('_')[-1]) for p in sorted((OUT/'routes'/split).glob('group_*.npz'))]
            if not ids:
                raise ValueError(f'No {split} routes')
        else:
            ids = range(score_l.COUNTS[split])
        keep,totals = [],[]
        for i in ids:
            row = score_l.scene(camera,i)
            if not row['inside'].all():
                if split in ADDED:
                    raise ValueError(f'Off-screen origin in {split} {i}')
                continue
            keep.append(i)
            totals.append(evaluate(split,i,row))
        total = np.sum(totals,axis=0)
        n = int(total[0])
        scores = {k:dict(mean=float(total[3+2*j]/n),jumps=int(total[4+2*j]))
                  for j,k in enumerate('AWBCD')}
        if split in ORIGINAL:
            prior = old_scores[split]['main']
            if n!=prior['steps'] or len(keep)!=prior['clips']:
                raise ValueError('M5 coverage mismatch')
            for key in 'AW':
                if (abs(scores[key]['mean']-prior[key]['mean'])>1.e-6 or
                       scores[key]['jumps']!=prior[key]['jumps']):
                    raise ValueError('M5 baseline mismatch')
        stored = {int(p.stem.split('_')[-1]) for p in (OUT/'pred'/split).glob('group_*.npz')}
        if stored!=set(keep):
            raise ValueError(f'Stale prediction files for {split}')
        report = dict(ids=keep,steps=n,accepted=int(total[1]),confirmed=int(total[2]),
                      scores=scores,source=fingerprint())
        (out/(split+'.json')).write_text(json.dumps(report,indent=2))
        print(split,len(keep),n,{k:(round(s['mean'],3),s['jumps']) for k,s in scores.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',nargs='+',choices=ORIGINAL+ADDED,default=ORIGINAL+ADDED)
    run(parser.parse_args().splits)
