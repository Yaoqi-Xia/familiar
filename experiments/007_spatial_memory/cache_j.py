"""Compile clean, fixed and perspective inputs once. D shares C's visual bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
import cv2
if __package__:
    from . import model_j as j, prepare_j, data_h, render_j, tracks_h
else:
    import model_j as j, prepare_j, data_h, render_j, tracks_h

ROOT=j.OUT/'cache'
ARMS=('A','B','C')


def cache_file(arm,split,i):
    return ROOT/arm/split/f'{i:04d}.npy'


def plan_split(head,split,ids,wait=False):
    while wait and not all(prepare_j.source(split,i).is_file() for i in ids):
        time.sleep(1)
    data=[prepare_j.sample(split,i) for i in ids]
    return j.plan(head,data_h.stack(data,'cuda'))


def read_rgb(split,i):
    with np.load(prepare_j.source(split,i)) as f:
        return f['rgb']


def resized(frames,foot,diam,arm,color='red'):
    if arm=='A':
        return np.stack([cv2.resize(x,(224,126),interpolation=cv2.INTER_AREA) for x in frames])
    return render_j.composite(frames,foot,24. if arm=='B' else diam,color=color)


def job(split,i,foot,diam,arms):
    raw=read_rgb(split,i)[1:]
    return {a:resized(raw,foot,diam,a) for a in arms}


def ordered(pool,fn,items,limit):
    pending=[]
    for args in items:
        pending.append(pool.submit(fn,*args))
        if len(pending)>=limit:
            yield pending.pop(0).result()
    for task in pending:
        yield task.result()


def dump(path,array):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part.npy')
    np.save(tmp,array)
    tmp.replace(path)


@torch.no_grad()
def compute(front,tail,images,bodygrid):
    inputs=torch.as_tensor(images,device='cuda')
    codes=[]; read=[]
    for start in range(0,len(inputs),96):
        cut=slice(start,start+96)
        prefix=front(inputs[cut])
        codes.append(prefix.half())
        read.append(tail(prefix,bodygrid[cut] if bodygrid is not None else None))
    return torch.cat(codes).cpu().numpy(),torch.cat(read).cpu().numpy()


@torch.no_grad()
def compile_split(front,tail,motion,split,arms,workers=3):
    start=time.perf_counter()
    n=j.SIZES[split]
    with ThreadPoolExecutor(workers) as pool:
        for first in range(0,n,32):
            ids=range(first,min(n,first+32))
            todo=[i for i in ids if not all(cache_file(a+'0',split,i).is_file() for a in arms)]
            if not todo:
                continue
            feet,ds=plan_split(motion.h,split,todo,wait=True)
            grids=torch.from_numpy(j.roi(feet,ds)).cuda()
            items=((split,i,feet[k],ds[k],arms) for k,i in enumerate(todo))
            for k,frames in enumerate(ordered(pool,job,items,workers+1)):
                i=todo[k]
                for arm in arms:
                    path=cache_file(arm+'0',split,i)
                    if path.exists():
                        continue
                    codes,feat=compute(front,tail,frames[arm],grids[k] if arm=='C' else None)
                    if not np.isfinite(feat).all():
                        raise ArithmeticError((split,i,arm))
                    dump(cache_file(arm,split,i),codes)
                    dump(path,feat)
                if i%8==7 or i==0:
                    print(split,i+1,'/'.join(arms),round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--splits',nargs='+',default=['pilot','val','train','trainlong'])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    modules=j.build()
    for s in args.splits:
        compile_split(*modules,s,args.arms,args.workers)
