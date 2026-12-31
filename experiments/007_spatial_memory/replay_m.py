"""007-M matched routes, validation lock and independent held-out replays."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile
import cv2
import numpy as np
import torch

if __package__:
    from . import base_m, match_m as local, prepare_j, scale_i as geo, tracks_h as paths, vision_g
else:
    import base_m, match_m as local, prepare_j, scale_i as geo, tracks_h as paths, vision_g

OUT = base_m.OUT
ARMS = ('B','C','R','D','O')


def version():
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('match_m.py','base_m.py','replay_m.py','refiner_e.py')}


def gray_sequence(file,n):
    """Decode small RGB chunks. Batch storage only, the live matcher keeps two references."""
    result = np.empty((n,360,640),np.uint8)
    with zipfile.ZipFile(file) as z, z.open('rgb.npy') as buf:
        if np.lib.format.read_magic(buf)!=(1,0):
            raise ValueError('Unsupported RGB version')
        shape,order,dtype = np.lib.format.read_array_header_1_0(buf)
        if shape!=(n,360,640,3) or order or dtype!=np.uint8:
            raise ValueError('RGB archive mismatch')
        for t in range(0,n,12):
            size = min(n-t,12)
            chunk = buf.read(size*360*640*3)
            frames = np.frombuffer(chunk,np.uint8).reshape(size,360,640,3)
            for j,frame in enumerate(frames):
                cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY,dst=result[t+j])
    return result


def recent_refs(frames,first,centers,chart,support):
    refs = np.zeros(len(first),dtype=np.int32)
    points = first.astype(float)
    hist = local.History()
    for j,(v,xy,h,ok) in enumerate(zip(first,centers,chart,support,strict=True)):
        refs[j] = hist.index
        if hist.index:
            points[j] = local.project(hist.chart,v)
        hist.update(j+1,frames[j+1],h,ok,xy,points[j])
    return refs,points


def match(net, frames, centers, first, chart, support, policies):
    t = np.arange(1,len(centers)+1)
    zeros = np.zeros_like(t)
    a,_ = local.evidence(net,frames,t,zeros,first,centers,policies)
    refs,points = recent_refs(frames,first,centers,chart,support)
    b = a.copy()
    keep = refs>0
    if keep.any():
        b[keep],_ = local.evidence(net,frames,t[keep],refs[keep],points[keep],centers[keep],policies)
    return dict(initial=a,near=b,refs=refs)


def diagnostic(net,frames,file,centers,paired,policies):
    """Simulator supplies the historical location only. Leave the current search unchanged."""
    with np.load(file) as z:
        world = z['world']
        h = z['H'][0]
        scale = geo.DISPLAY/geo.center_scale(geo.coefficients(h))/geo.NOMINAL
        pivot = world[-1] if paired else world[0]
        points = geo.project(h,pivot+(world[1:]-pivot)*scale)
    t = np.arange(1,len(centers)+1)
    e,_ = local.evidence(net,frames,t,np.zeros_like(t),points,centers,policies)
    return e,points


def query_clip(net,split,i,policies):
    file = prepare_j.source(split,i)
    with np.load(paths.path(OUT/'base'/split,i)) as z:
        data = dict(z)
    frames = gray_sequence(file,len(data['M0']))
    results = []
    for suffix in ('','_paired'):
        if 'M0'+suffix not in data:
            continue
        xy = data['M0'+suffix]
        first = data['first'+suffix][1:]
        candidates = match(net,frames,xy[1:],first,data['chart'],data['support'],policies)
        # No simulator field is an input of match, History, or local.output.
        oracle,target = diagnostic(net,frames,file,xy[1:],bool(suffix),policies)
        results.append(dict(candidates,oracle=oracle,xy=xy,historical_error=geo.norm(first-target)))
    return dict(seed=data['seed'],M0_size=data['M0_size']),results


def combine(info,policy):
    xy = info['xy']
    center = xy[1:]
    refs = info['refs']
    zero = np.zeros_like(refs)
    b,bc = local.output(center,info['initial'],None)
    c,cc = local.output(center,info['initial'],policy)
    r,rc = local.output(center,info['near'],policy)
    d = np.where(cc[:,None],c,r)
    o,oc = local.output(center,info['oracle'],None)
    strict,sc = local.output(center,info['oracle'],policy)
    rows = dict(B=(b,bc,zero), C=(c,cc,zero), R=(r,rc,refs),
                D=(d,cc|rc,np.where(cc,0,refs)),O=(o,oc,zero),OS=(strict,sc,zero))
    out = dict(M0=xy)
    for arm,(p,mask,ref) in rows.items():
        out[arm] = np.vstack([xy[0],p])
        out[arm+'_accept'] = mask
        out[arm+'_ref'] = ref
    return out


def export(split,i,meta,results,policy):
    info = results[0]
    output = dict(meta,**combine(info,policy))
    for k in ('initial','near','oracle','historical_error'):
        output['diag_'+k] = info[k]
    if len(results)>1:
        output.update({k+'_paired':v for k,v in combine(results[1],policy).items()})
    paths.save(paths.path(OUT/'pred'/split,i),**output)


def validate(rows):
    # Rank a common reliability rule on the three filtered modes, with no oracle scores.
    result = []
    for policy in local.POLICIES:
        scores = {}
        trials = [combine(info,p) for info,target in rows for p in (policy,)]
        for arm in ('M0','B','C','R','D'):
            error = np.stack([trial[arm]-row[1] for trial,row in zip(trials,rows,strict=True)])
            px = geo.norm(error[:,1:])
            step = geo.norm(np.diff(error,axis=1))
            values = dict(mean=float(px.mean()),p95=float(np.percentile(px,95)),
                          step=float(step.mean()),jumps=int((step>20.).sum()))
            values['cost'] = values['mean']+.2*values['p95']+1.5*values['step']+100*values['jumps']/px.size
            scores[arm] = values
        result.append(dict(policy=policy,metrics=scores,
                           cost=float(np.mean([scores[k]['cost'] for k in ('C','R','D')]))))
    best = min(range(len(result)),key=lambda i:result[i]['cost'])
    pick = min(('C','R','D'),key=lambda a:result[best]['metrics'][a]['cost'])
    return dict(policy=result[best]['policy'],selection=best,primary=pick,candidates=result,
                validation='val 128 clips, minimize shared mean cost across C/R/D, ties to earlier rule',
                objective='mean + .2*p95 + 1.5*step + 100*jump_rate',sources=version(),
                checkpoint=vision_g.E_HASH,seed=70801,batch=local.BATCH)


def run(splits):
    vision_g.prepare()
    net = local.load()
    lock = OUT/'lock.json'
    start = time.perf_counter()
    for split in splits:
        tuning = split=='val'
        if tuning:
            policies = local.POLICIES
            saved,rows = [],[]
        else:
            record = json.loads(lock.read_text())
            if record['sources']!=version() or record['checkpoint']!=vision_g.E_HASH:
                raise ValueError('Run validation with these sources before testing')
            policies = (record['policy'],)
        count = prepare_j.COUNTS[split]
        steps = 0
        for i in range(count):
            meta,results = query_clip(net,split,i,policies)
            steps += len(results[0]['xy'])-1
            if tuning:
                with np.load(prepare_j.source(split,i)) as z:
                    target = geo.labels(z['H'],z['world'],False)['virtual']
                rows.append((results[0],target))
                saved.append((meta,results))
            else:
                export(split,i,meta,results,policies[0])
            if i==0 or (i+1)%(8 if split=='long' else 32)==0:
                print(split,i+1,steps,round(time.perf_counter()-start,1),'s',
                      round(torch.cuda.max_memory_allocated()/2**20),'MiB',flush=True)
        if tuning:
            record = validate(rows)
            lock.write_text(json.dumps(record,indent=2,allow_nan=False))
            print('selected on val',record['primary'],record['policy'],flush=True)
            for i,(meta,results) in enumerate(saved):
                export(split,i,meta,results,record['policy'])
            del saved,rows
        print(split,'done',steps,round(time.perf_counter()-start,1),'s',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',nargs='+',choices=base_m.SPLITS,default=base_m.SPLITS)
    a = parser.parse_args()
    run(a.splits)
