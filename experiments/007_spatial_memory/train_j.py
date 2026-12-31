"""Matched A/B/C/D fine tuning. Evaluation and simulated truth stay outside the observation path."""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import body_f, cache_j, data_h, model_j as j, prepare_j, train_h
else:
    import body_f, cache_j, data_h, model_j as j, prepare_j, train_h

GPU='cuda'
LENGTHS=(2000,4000,1000)
KEYS=('visual','start','motion','chart','bank','cue','truth','loop','stationary','match','plane')


def group(arm):
    return 'C' if arm in ('D','G') else arm


def fetch(arm,split,i,prefix):
    path=cache_j.cache_file(group(arm)+('' if prefix else '0'),split,i)
    return np.load(path,mmap_mode='r' if prefix else None)


def configure(motion,tail,stage,graph):
    for module in (motion,tail):
        module.zero_grad(set_to_none=True)
        module.requires_grad_(False)
    h=motion.h
    for m in [h.space.spatial,h.space.accept,h.space.embed,h.space.query,h.local,
              h.motion,h.mix,h.memory,h.correct]:
        m.requires_grad_(True)
    groups=[]
    factor=.25 if stage==3 else 1.
    def add(module,lr):
        params=[p for p in module.parameters() if p.requires_grad]
        groups.append(dict(params=params,lr=torch.tensor(lr*factor,device=GPU),initial=lr*factor))
    add(motion,.0001 if stage==1 else .00005)
    if stage>1:
        add(tail.blocks.requires_grad_(True),1.e-5)
        add(tail.f1.requires_grad_(True),2.e-5)
    return torch.optim.AdamW(groups,weight_decay=.001,fused=True,capturable=graph)


def train_loss(motion,d,feature,state=None,previous_error=None,endpoint_weight=1.):
    xy,logit,flags,_,state=motion(d,feature,state)
    e=xy-d['truth']
    delta=e.diff(dim=1,prepend=torch.zeros_like(e[:,:1]) if previous_error is None else previous_error)
    dist=e.detach().norm(dim=-1)
    quality=F.binary_cross_entropy_with_logits(logit,(dist<5.).float())
    position=F.smooth_l1_loss(e,torch.zeros_like(e),reduction='none').mean(-1)
    change=F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none').mean(-1)
    loss=(position*(1.+.3*d['loop'])).mean()
    loss=loss+.1*endpoint_weight*position[:,-1].mean()
    matching=F.binary_cross_entropy_with_logits(flags,torch.stack([d['match'],d['plane']],-1))
    loss=loss+(change*(.5+.3*d['stationary'])).mean()+.2*matching+.1*quality
    return loss,dist.mean(),state,e[:,-1:].detach()


def read_visual(tail,code,bodygrid,global_pool):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return tail(code.float(),bodygrid,global_pool).float()


def detach(tree):
    if isinstance(tree,tuple):
        return tuple(map(detach,tree))
    return tree.detach()


def data_cache(split,motion):
    rows=[prepare_j.sample(split,i,True) for i in range(j.SIZES[split])]
    data=data_h.stack(rows,'cpu',KEYS)
    # A single fixed initial descriptor is allowed. The previous fused grid
    # is carried by Motion, not read from future clean observations.
    data['visual']=data['visual'][:,:1].clone()
    with torch.no_grad():
        feet,diam=j.plan(motion.h,{k:v.cuda() for k,v in data.items() if k in ('visual','motion','chart','start')})
        data['roi']=torch.from_numpy(j.roi(feet,diam))
    return data


def slice_data(batch,start,end):
    return {k:v if k in ('start','visual') else v[:,start:end] for k,v in batch.items()}


def train_batch(motion,tail,opt,d,prefix,arm,stage,chunk):
    opt.zero_grad(set_to_none=True)
    batch,t=d['motion'].shape[:2]
    error=0.
    state=previous_error=None
    for i in range(0,t,chunk):
        stop=min(i+chunk,t)
        part=slice_data(d,i,stop)
        if stage==1:
            feat=prefix[:,i:stop]
        else:
            code=prefix[:,i:stop].flatten(0,1)
            feat=read_visual(tail,code,part['roi'] if arm in ('D','G') else None,arm=='G')
            feat=feat.reshape(batch,stop-i,-1)
        endpoint_weight=t/(stop-i) if stop==t else 0.
        loss,dist,state,previous_error=train_loss(motion,part,feat,state,previous_error,endpoint_weight)
        (loss*((stop-i)/t)).backward()
        state=detach(state)
        error=error+dist*((stop-i)/t)
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],1.)
    opt.step()
    return error


def read_stage1(arm,split):
    width=774 if arm in ('D','G') else 582
    if arm=='G':
        # Parameter-matched control. Reuse exactly the cached C RGB and
        # replace only the body read by average pooling over all patches.
        return torch.from_numpy(np.stack([np.load(cache_j.cache_file('G0',split,i)) for i in range(j.SIZES[split])]))
    return torch.from_numpy(np.stack([fetch(arm,split,i,False)[:,:width] for i in range(j.SIZES[split])]))


class Batches:
    """CPU prefetched minibatches backed by half precision frozen-prefix files."""
    def __init__(self,arm,split,stage,data):
        self.arm,self.split,self.stage=arm,split,stage
        self.data=data
        if stage==1:
            self.ready=read_stage1(arm,split).to(GPU)
            self.data={k:v.to(GPU) for k,v in data.items()}
        elif stage==2:
            # Only 32-step prefixes are sampled in this stage. A contiguous
            # host block avoids repeated random multi-gigabyte SSD reads.
            self.source=np.empty((j.SIZES[split],32,197,192),dtype=np.float16)
            for i in range(len(self.source)):
                self.source[i]=fetch(arm,split,i,True)[:32]
        else:
            self.source=[fetch(arm,split,i,True) for i in range(j.SIZES[split])]

    def cpu_batch(self,ids,t):
        if self.stage==1:
            return ids,t
        code=torch.empty(len(ids),t,197,192,dtype=torch.float16,pin_memory=True)
        np.stack([self.source[i][:t] for i in ids],out=code.numpy())
        return code,ids,t

@torch.no_grad()
def validate(model,tail,arm,split,stage,data):
    preds=[]
    tail.eval()
    for i in range(len(data['start'])):
        d={k:v[i:i+1].cuda() for k,v in data.items()}
        code=torch.from_numpy(np.array(fetch(arm,split,i,True))).cuda()
        feat=tail(code.float(),d['roi'] if arm in ('D','G') else None,arm=='G')[None]
        preds.append(model(d,feat)[0])
    tail.train()
    return train_h.score_table(torch.cat(preds),data['truth'].cuda())


def tasks(stage,n,rng,pilot):
    for i in range(n):
        split='pilot' if pilot else 'train'
        if stage==1:
            b,t=8,32 if i<n//2 else 96
        elif stage==2:
            b,t=8,32
        elif not pilot and i%3:
            b,t,split=1,240,'trainlong'
        else:
            b,t=2,96
        yield split,rng.integers(j.SIZES[split],size=b),t


def run(arm,seed,pilot,graph,steps,folder,shared=None):
    if (folder/'lock.json').exists():
        raise FileExistsError(folder)
    folder.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    front,tail,model=j.build(GPU,arm in ('D','G'))
    del front
    model.train()
    tail.train()
    print('start',arm,seed,steps,'graph',graph,'pilot',pilot,flush=True)
    start=time.perf_counter()
    split='pilot' if pilot else 'train'
    validation='pilot' if pilot else 'val'
    sets={} if shared is None else shared
    for s in sorted({split,validation}):
        if s not in sets:
            sets[s]=data_cache(s,model)
    before=validate(model,tail,arm,validation,1,sets[validation])
    print('before',before,flush=True)
    history=[]
    best=None
    torch.cuda.reset_peak_memory_stats()
    for stage,n in enumerate(steps,1):
        if stage==3 and not pilot and 'trainlong' not in sets:
            sets['trainlong']=data_cache('trainlong',model)
        model.zero_grad(set_to_none=True)
        opt=configure(model,tail,stage,graph)
        batches={s:Batches(arm,s,stage,sets[s]) for s in sets if s==split or (stage==3 and s=='trainlong')}
        device_data={s:{k:v.cuda() for k,v in a.data.items()} for s,a in batches.items()}
        schedule=list(tasks(stage,n,rng,pilot))
        graphs={}
        warmed={}
        def provide(s,ids,t):
            return s,batches[s].cpu_batch(ids,t)
        running=0.
        tic=time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            feed=cache_j.ordered(pool,provide,schedule,4)
            for step,(s,part) in enumerate(feed,1):
                d=device_data[s]
                if stage==1:
                    ids,t=part
                    code=batches[s].ready
                else:
                    code,ids,t=part
                idx=torch.from_numpy(ids).to(device=GPU,dtype=torch.long,non_blocking=True)
                rate=min(step/max(min(n//5,100),1),1.)*(.12+.88*.5*(1+math.cos(math.pi*step/n)))
                for g in opt.param_groups:
                    g['lr'].fill_(rate*g['initial'])
                key=s,len(ids),t
                if key not in graphs:
                    fixed_idx=idx.clone()
                    buf=code if stage==1 else code.cuda(non_blocking=True)
                    def iteration():
                        sample=data_h.sequence(d,t,fixed_idx)
                        input_tensor=buf[fixed_idx,:t] if stage==1 else buf
                        return train_batch(model,tail,opt,sample,input_tensor,arm,stage,60 if t==240 else t)
                    if not graph or warmed.get(key,0)<4:
                        value=iteration()
                        warmed[key]=warmed.get(key,0)+1
                    else:
                        capture=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(capture):
                            value=iteration()
                        graphs[key]=(capture,fixed_idx,buf,value)
                        capture.replay()
                else:
                    capture,fixed_idx,buf,value=graphs[key]
                    fixed_idx.copy_(idx)
                    if stage>1:
                        buf.copy_(code,non_blocking=True)
                    capture.replay()
                running=running+value.detach()
                if step%8==0 and stage>1:
                    torch.cuda.current_stream().synchronize()
                if step%100==0 or step==n or step==10:
                    print(arm,stage,step,'px',round(float(running)/step,4),'s',round(time.perf_counter()-tic,2),
                          'peak MB',round(torch.cuda.max_memory_allocated()/1e6),flush=True)
                if step==n or (stage==2 and step==n//2 and not pilot):
                    scores=validate(model,tail,arm,validation,stage,sets[validation])
                    if not np.isfinite(scores['score']):
                        raise ArithmeticError(scores)
                    item=dict(stage=stage,update=step,elapsed=time.perf_counter()-start,**scores)
                    print('validate',arm,item,flush=True)
                    history.append(item)
                    if best is None or scores['score']<best['score']:
                        best=item
                        train_h.save(folder/'best.pt',dict(tail=tail.state_dict(),motion=model.state_dict()))
                    train_h.json_write(folder/'progress.json',dict(before=before,history=history))
        graphs.clear()
        del batches,device_data,opt,buf
        torch.cuda.empty_cache()
    train_h.json_write(folder/'lock.json',dict(arm=arm,seed=seed,pilot=pilot,steps=steps,before=before,
        history=history,best=best,sha256=body_f.digest(folder/'best.pt'),peak_bytes=torch.cuda.max_memory_allocated()))
    print('locked',folder,best,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--no-graph',action='store_true')
    p.add_argument('--arms',nargs='+',choices=['A','B','C','D','G'],default=['C','D','A','B'])
    p.add_argument('--seed',type=int,default=j.SEED)
    p.add_argument('--folder',type=Path)
    p.add_argument('--wait-cache',action='store_true')
    args=p.parse_args()
    if not args.pilot:
        for split in ('train','trainlong'):
            check=json.loads((j.OUT/f'verify_{split}.json').read_text())
            if check['rgb_crc_matches']!=j.SIZES[split]:
                raise ValueError('Incomplete recovery for '+split)
        if args.wait_cache:
            for split in ('train','trainlong'):
                for i in range(j.SIZES[split]):
                    for arm in sorted(set(map(group,args.arms))):
                        while not cache_j.cache_file(arm+'0',split,i).exists():
                            time.sleep(3.)
                    if (i+1)%64==0:
                        print('cached',split,i+1,flush=True)
    dest=args.folder or j.OUT/('smoke' if args.pilot else 'models' if args.seed==j.SEED else 'repeat_'+str(args.seed))
    if 'G' in args.arms:
        with torch.no_grad():
            _,frozen,_=j.build(GPU)
            split='pilot' if args.pilot else 'train'
            for i in range(j.SIZES[split]):
                path=cache_j.cache_file('G0',split,i)
                if not path.exists():
                    code=torch.from_numpy(np.array(fetch('C',split,i,True))).cuda()
                    global_feature=frozen(code.float(),True,True).cpu().numpy()
                    global_feature[:,:582]=fetch('C',split,i,False)[:,:582]
                    cache_j.dump(path,global_feature)
            del frozen
    shared={}
    for arm in args.arms:
        run(arm,args.seed,args.pilot,not args.no_graph,(24,16,9) if args.pilot else LENGTHS,dest/arm,shared)


if __name__=='__main__':
    main()
