"""Causal feedback stress tests. No feedback run participates in selection."""
import argparse
import json
import time

import numpy as np
import torch

if __package__:
    from . import cache_j, data_h, prepare_j, model_j as j, runtime_j, train_h
else:
    import cache_j, data_h, prepare_j, model_j as j, runtime_j, train_h


def transport(last_base,xy,delta):
    points=np.stack([last_base,xy],axis=1)
    a=points@delta[:,:2,:2].transpose(0,2,1)+delta[:,None,:2,2]
    z=(points*delta[:,None,2,:2]).sum(-1,keepdims=True)+delta[:,None,2,2:]
    warped=a/np.maximum(z,.12)
    return (warped[:,1]-warped[:,0]).clip(-32.,32.)


def summary(pred,true,valid):
    errors=np.linalg.norm(pred-true,axis=-1)
    return dict(mean=float(errors.mean()),p95=float(np.percentile(errors,95)),
                endpoint=float(errors[:,-1].mean()),invalid=float(1.-valid.mean()))


def block(arm,modules,split,ids,gains):
    front,tail,motion=modules
    rows=[prepare_j.sample(split,i,True) for i in ids]
    images=[cache_j.read_rgb(split,i) for i in ids]
    d=data_h.stack(rows,'cuda')
    baseline,dia=j.plan(motion.h,d)
    true=np.stack([r['truth'] for r in rows])
    cue=np.stack([r['cue'] for r in rows])
    delta=np.stack([r['delta'] for r in rows])
    b,t=baseline.shape[:2]
    m=len(gains)
    weights=np.repeat(np.asarray(gains,dtype=np.float32),b)[:,None]
    state=None
    results=[]
    prior_valid=None
    adjustments=[]
    for i in range(t):
        foot=np.tile(baseline[:,i],(m,1))
        if i:
            delta_uv=transport(np.tile(baseline[:,i-1],(m,1)),results[-1][:,:2],
                               np.tile(delta[:,i],(m,1,1)))
            gate=prior_valid & np.tile(cue[:,i,0]>=6/32,m)
            foot+=delta_uv*weights*gate[:,None]
        adjustments.append(foot-np.tile(baseline[:,i],(m,1)))
        diameter=np.tile(dia[:,i],m)
        frames=[img[i+1] for img in images]*m
        resized=cache_j.resized(frames,foot,diameter,'C')
        prefix=front(torch.as_tensor(resized,device='cuda')).half().float()
        grid=torch.as_tensor(j.roi(foot,diameter),device='cuda') if arm=='D' else None
        features=tail(prefix,grid)
        step={k:(v if k=='start' else v[:,:1] if k=='visual' else v[:,i:i+1])
              for k,v in d.items() if k!='reference'}
        step={k:v.repeat(m,*([1]*(v.ndim-1))) for k,v in step.items()}
        xy,logit,_,_,state=motion(step,features[:,None],state)
        result=torch.cat([xy[:,0],logit.sigmoid()],1).cpu().numpy()
        results.append(result)
        prior_valid=j.valid(result[:,:2],result[:,2],np.tile(cue[:,i],(m,1)))
    estimates=np.stack(results,1).reshape(m,b,t,3)
    movement=np.stack(adjustments,1).reshape(m,b,t,2)
    if not np.isfinite(estimates).all():
        raise ArithmeticError((arm,split,ids))
    return estimates,movement,true,cue


@torch.inference_mode()
def evaluate(arm,split,folder,batch,count):
    assert split in ('pilot','val')
    modules=runtime_j.networks(arm,'cuda',folder/arm)
    gains=[0.,.5,1.]
    start=time.perf_counter()
    outputs=[]
    for i in range(0,count,batch):
        outputs.append(block(arm,modules,split,range(i,min(count,i+batch)),gains))
        if (i+batch)%32==0 or i+batch>=count:
            print(arm,min(i+batch,count),round(time.perf_counter()-start,1),flush=True)
    pred,move,truth,cue=[np.concatenate(parts,axis=1 if k<2 else 0)
                         for k,parts in enumerate(zip(*outputs))]
    report={}
    for i,gain in enumerate(gains):
        xy=pred[i,...,:2]
        valid=j.valid(xy,pred[i,...,2],cue)
        stats=summary(xy,truth,valid)
        norm=lambda a:np.linalg.norm(a,axis=-1)
        stats.update(render_displacement=float(norm(move[i]).mean()),
                     output_displacement=float(norm(xy-pred[0,...,:2]).mean()),
                     p95_shift=float(np.percentile(norm(xy-pred[0,...,:2]),95)),
                     last_24=float(norm(xy-truth)[:,-24:].mean()))
        report[str(gain)]=stats
    return report,pred,move


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--arms',nargs='+',default=['C','D'])
    args=p.parse_args()
    folder=j.OUT/('smoke' if args.pilot else 'models')
    results={}
    label='pilot' if args.pilot else 'val'
    for arm in args.arms:
        results[arm],pred,move=evaluate(arm,label,folder,args.batch,4 if args.pilot else 128)
        np.savez(j.OUT/f'feedback_{label}_{arm}.npz',pred=pred,move=move)
        train_h.json_write(j.OUT/f'feedback_{label}.json',results)
        print(arm,results[arm],flush=True)
