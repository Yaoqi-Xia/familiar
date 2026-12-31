"""Independent inference on all contacts, including failed/unreliable steps."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import agent_h, data_h, runtime_h, tracks_h as paths, vision_g
else:
    import agent_h, data_h, runtime_h, tracks_h as paths, vision_g


def static(data,case):
    if case=='D':
        return data
    out={**data}
    if case in 'AC':
        out['visual']=np.broadcast_to(data['visual'][0],data['visual'].shape)
        out['bank']=np.broadcast_to(data['bank'][0],data['bank'].shape).copy()
        out['bank'][:,:,2:4]=0.
        out['bank'][:,:,4]=1.
        out['bank'][:,:,6]=0.
        out['chart']=np.broadcast_to(np.eye(3),data['chart'].shape)
        out['delta']=np.broadcast_to(np.eye(3),data['delta'].shape)
        out['cue']=np.zeros_like(data['cue'])
        out['cue'][:,0]=1.
        out['reference']=np.zeros_like(data['reference'])
    if case in 'AB':
        out['motion']=np.zeros_like(data['motion'])
    return out


def prediction(net,arm,batch,ablate=False):
    xy,logit=net(batch,arm,ablate=ablate)[:2]
    return (torch.cat([batch['start'][:,None],xy],1).cpu().numpy(),logit.sigmoid().cpu().numpy())


@torch.inference_mode()
def block(out,split,ids,nets,old,replicate=False,rows=None):
    if rows is None:
        rows=[data_h.sample(out,split,i,supervision=False) for i in ids]
    cases='DABC' if old is not None and not replicate else 'D'
    results=[{} for _ in rows]
    for case in cases:
        inputs=[static(row,case) for row in rows]
        batch=data_h.stack(inputs,'cuda')
        suffix='' if case=='D' else '_'+case
        for a in ('H1',*nets):
            if a=='H1':
                xy=np.stack([runtime_h.local_path(r) for r in inputs])
                conf=np.stack([r['cue'][:,0] for r in inputs])
            else:
                xy,conf=prediction(nets[a],a,batch)
            for r,d,p,c in zip(results,inputs,xy,conf):
                r[a+suffix]=p
                if case=='D':
                    inside=(p[1:]>=0).all(1)&(p[1:]<=[639,359]).all(1)
                    r[a+'_conf']=np.r_[np.float32(1.),c]
                    r[a+'_valid']=np.r_[True,inside & (d['cue'][:,0]>=6/32) & (c>=.05)]
    if replicate:
        return results
    if split=='test':
        erased=[data_h.sample(out,split,i,erase=True,supervision=False) for i in ids]
        controls={'erase':prediction(nets['H4'],'H4',data_h.stack(erased,'cuda'))[0],
                  'noread':prediction(nets['H4'],'H4',batch,True)[0],
                  'short_only':prediction(nets['H4'],'H3',batch)[0],
                  'no_agent':prediction(nets['H3'],'H2',batch)[0]}
        for name,pred in controls.items():
            for r,p in zip(results,pred):
                r[name]=p
    for r,d,i in zip(results,rows,ids):
        r['switch']=np.r_[False,np.diff(d['reference'],prepend=0)!=0]
        if old is not None:
            r.update({a:old[a][i,3] for a in ('G2','G3','Multi')})
        else:
            with np.load(paths.path(out/'h0'/split,i)) as f:
                r.update(dict(f))
    return results


def selection(out,seed):
    path=out/'locked.json' if seed is None else out/f'seed_{seed}'/'selection.json'
    lock=json.loads(path.read_text())
    return lock['winner'],lock['seed']


def wait_file(f,wait):
    until=time.perf_counter()+wait
    while not f.exists():
        if time.perf_counter()>until:
            raise TimeoutError(f)
        time.sleep(2)


def main(out,splits,seed=None,wait=3600,all_seeds=False):
    vision_g.prepare()
    start=time.time()
    wait_file(out/('locked.json' if seed is None else f'seed_{seed}/selection.json'),wait)
    winner,record=selection(out,seed)
    print('Locked',record,winner)
    nets={a:runtime_h.restore(out,a,'cuda',seed) for a in agent_h.ACTIVE}
    replicas={}
    if all_seeds:
        if seed is not None:
            raise ValueError('Choose --all-seeds or --seed')
        for other in (70802,70803):
            replicas[other]={a:runtime_h.restore(out,a,'cuda',other) for a in agent_h.ACTIVE}
    folder=out/('pred' if seed is None else f'rep_{seed}')
    for split in splits:
        old=None
        if split.startswith('reg'):
            with np.load(vision_g.OUT/('test.npz' if split=='reg' else 'long.npz')) as f:
                old={a:f[a] for a in ('G2','G3','Multi')}
        size=1 if split=='long' else 4 if split=='reglong' else 16
        for i in range(0,paths.COUNTS[split],size):
            ids=range(i,i+size)
            files=[paths.path(folder/split,j) for j in ids]
            if all(f.exists() for f in files) and all(paths.path(out/f'rep_{s}'/split,j).exists()
                                                      for s in replicas for j in ids):
                continue
            for j in ids:
                for sub in (['tracks','visual','h0'] if old is None and seed is None else ['tracks','visual']):
                    wait_file(paths.path(out/sub/split,j),wait)
            rows=[data_h.sample(out,split,i,supervision=False) for i in ids]
            results=block(out,split,ids,nets,old,seed is not None,rows)
            for f,r in zip(files,results):
                paths.save(f,**r)
            for s,rep in replicas.items():
                more=block(out,split,ids,rep,old,True,rows)
                for j,r in zip(ids,more):
                    paths.save(paths.path(out/f'rep_{s}'/split,j),**r)
            if i%32==0 or i+size==paths.COUNTS[split]:
                print(split,i+size,round(time.time()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=paths.OUT)
    p.add_argument('--splits',nargs='+',default=['test','unseen','reg','reglong','long'])
    p.add_argument('--seed',type=int)
    p.add_argument('--all-seeds',action='store_true')
    args=p.parse_args()
    main(args.out,args.splits,args.seed,all_seeds=args.all_seeds)
