"""007-O paired 15 Hz desk walks. Use python -m experiments.007_spatial_memory.benchmark_o.

Only scoring and the two explicitly named oracles can see synthetic annotations.
Reuse identical stationary observations in memory. No images saved by default.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from time import perf_counter

import cv2
import numpy as np

from runtime import behavior, localization, geometry, spatial_map
from .scene_o import Scene, Studio, CASES

OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o'
Y,X = np.indices((96,96))
OFFSETS = np.stack((X-48,Y-48),axis=-1)*.25
ARMS = ('N','O','depth','oracle')


def measure(s,i,m,f):
    """Aggregate visible desk segmentation and independent local grid counts."""
    xy = m.center+OFFSETS
    truth = s.truth(i,xy)
    q = xy@f['H'][:,:2].T+f['H'][:,2]
    uv = q[:,:,:2]/np.maximum(.001,q[:,:,2:])
    visible = (q[:,:,2]>.1)&(uv>=0).all(2)&(uv<[640,360]).all(2)
    region = visible & ((OFFSETS**2).sum(-1)<=8**2)
    # Ideal centers with clearance on the actual desk, restricted to visible
    # centers. Hidden support still counts in recall, so caution has a cost.
    free = cv2.erode((truth==1).astype('uint8'),spatial_map._footprint(),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    a,b = m.walkable&region,free&region
    c = Counter(walk_hit=int((a&b).sum()),walk_pred=int(a.sum()),walk_true=int(b.sum()),
                off_true=int((region&(truth==0)).sum()),off_wrong=int((a&(truth==0)).sum()))
    for name,label in [('high',2),('low',3)]:
        target = (truth==label)&region
        c[name+'_hit'] = int((target&(m.grid[:,:,3]>0)).sum())
        c[name+'_true'] = int(target.sum())
    desk = f['label'][::4,::4]==1
    support = m.support[::4,::4]
    c.update(plane_hit=int((desk&support).sum()),plane_union=int((desk|support).sum()),
             maps=1,valid=int(m.valid),usable=int(m.valid and m.walkable.any()))
    values = {}
    if m.valid:
        values['angle'] = float(np.degrees(np.arccos(np.clip(f['normal']@m.plane[:3],-1,1))))
        h = np.abs(m.heights[::4,::4][desk])
        h = h[np.isfinite(h)]
        if h.size:
            values['height'] = float(np.median(h))
    return c,values


def footprint(h,p):
    v = h[:,:2]@p+h[:,2]
    return v[:2]/max(.1,v[2]),float(np.sqrt(abs(np.linalg.det(h))/max(.1,v[2])**3))


def evaluate_arm(s,arm,frames,track,steps):
    use = arm!='N'
    m = spatial_map.SpatialMap()
    body = behavior.Body(6)
    counts = Counter()
    values = {'angle':[],'height':[],'jitter':[]}
    prev = None
    reason = Counter()
    detected = reopened = None
    trajectory = []
    for i in range(steps):
        h,grade = track[i]
        if i%5==0:
            f,pred = frames[s.key(i)]
            if arm=='oracle':
                h = f['H']
            if use:
                if arm=='O':
                    m.update(pred.depth,pred.K,h,body.pos,i/15.,pred.normal)
                else:
                    m.update(f['depth'],f['K'],h,body.pos,i/15.)
                if m.reason:
                    reason[m.reason] += 1
                c,v = measure(s,i,m,f)
                counts.update(c)
                for k,value in v.items():
                    values[k].append(value)
                if m.valid:
                    sample = m.heights[::8,::8]
                    mask = f['label'][::8,::8]==1
                    if prev is not None and s.case!='camera':
                        diff = abs(sample-prev[0])[mask&prev[1]]
                        diff = diff[np.isfinite(diff)]
                        if diff.size:
                            values['jitter'].append(float(np.percentile(diff,95)))
                    prev = sample,mask
                else:
                    prev = None
                if s.case=='dynamic' and m.valid:
                    obj = s.props[0]
                    col,row = np.rint((np.array([obj.x,obj.y])-m.center)*4+48).astype(int)
                    if 0<=row<96 and 0<=col<96:
                        if 30<=i<90 and detected is None and m.grid[row,col,3]:
                            detected = (i-30)/15.
                        if 90<=i<150 and detected is not None and reopened is None and m.walkable[row,col]:
                            reopened = (i-90)/15.
        if arm=='oracle':
            h = frames[s.key(i-i%5)][0]['H']
            grade = 'good'
        if i%150==15 and body.plan=='idle':
            body.key('route')
        body.tick(1/15.,grade,lambda xy:footprint(h,xy),allow=m.allow if use else None)
        trajectory.append(body.pos.copy())
    pos = np.array(trajectory)
    # Exact distance to primitive footprints, independent of the estimated map.
    collision = np.zeros(steps,bool)
    for prop in s.props:
        dx,dy = abs(pos-[prop.x,prop.y]).T
        if prop.round:
            gap = np.hypot(dx,dy)-prop.rx
        else:
            gap = np.hypot(np.maximum(0,dx-prop.rx),np.maximum(0,dy-prop.ry))
        collision |= gap<.5
    if s.case=='dynamic':
        collision &= np.isin(np.arange(steps)%150,np.arange(30,90))
    left,right,near,far = s.bounds
    falls = ((pos<[left+.5,near+.5])|(pos>[right-.5,far-.5])).any(1)
    reached = bool((np.linalg.norm(pos-s.goal,axis=1)<.05).any())
    return dict(counts=counts,reason=reason,values=values,detected=detected,reopened=reopened,
                hit=bool(collision.any()),collision_frames=int(collision.sum()),edge=bool(falls.any()),
                reached=reached,success=reached and not collision.any() and not falls.any(),
                max_x=float(pos[:,0].max()),moved=bool((np.linalg.norm(pos,axis=1)>.1).any()))


def episode(s,model,engine,steps,executor):
    # Compare all controllers on one common measured tracker replay. The
    # maintained correction uses the prescribed unblocked probe trajectory.
    frames,track = {},[]
    for i in range(steps):
        f = s.frame(i)
        key = s.key(i)
        if i%5==0 and key not in frames:
            frames[key] = (f,executor.submit(engine.infer,f['rgb']))
        if i==0:
            model.reset(f['rgb'],s.click,0.)
        else:
            model.observe(f['rgb'],i/15.)
            model.locate([np.clip((i-15)*1.4/15.,0.,6.),0.])
        track.append((model.matrix(),model.latest['quality']))
    frames = {k:(f,job.result()) for k,(f,job) in frames.items()}
    return dict(index=s.index,case=s.case,seed=s.seed,steps=steps,
                quality=Counter(x[1] for x in track),
                forward_ms=[p.ms for _,p in frames.values()],
                arms={arm:evaluate_arm(s,arm,frames,track,steps) for arm in ARMS})


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--indices',type=int,nargs='+')
    p.add_argument('--name',default='main')
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--resume',action='store_true')
    opt = p.parse_args()
    out = OUT/opt.name
    out.mkdir(exist_ok=True,parents=True)
    indices = opt.indices or [j+32*k for j in range(32) for k in range(8)]
    start = perf_counter()
    model = localization.Localizer()
    engine = geometry.Geometry()
    try:
        with Studio() as st, ThreadPoolExecutor(max_workers=1) as worker:
            for i in indices:
                target = out/f'{i:03d}.json'
                if opt.resume and target.exists():
                    continue
                with Scene(i,studio=st) as s:
                    item = episode(s,model,engine,opt.steps,worker)
                target.write_text(json.dumps(item,allow_nan=False),encoding='utf8')
                c = item['arms']['O']['counts']
                print(i,item['case'],c['valid'],c['usable'],item['arms']['O']['success'],
                      'elapsed',round(perf_counter()-start,1),flush=True)
    finally:
        engine.close()


if __name__=='__main__':
    run()
