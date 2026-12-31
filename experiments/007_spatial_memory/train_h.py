"""Stage-wise training, validation-only selection, locked independent trials."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import agent_h, data_h, tracks_h as paths, vision_g, body_f
else:
    import agent_h, data_h, tracks_h as paths, vision_g, body_f

SEEDS=(70801,70802,70803)
CANDIDATES=('H2','H3','H4','H5i','H5n')
DEFAULT_STEPS=(4000,4000,6000,2000)


def create(seed,device):
    torch.manual_seed(seed)
    f2=body_f.restore(body_f.source('cpu'),body_f.OUT,'F2')
    return agent_h.Agent(f2).to(device)


def score_table(pred,true):
    err=pred-true
    distance=err.norm(dim=-1).flatten()
    step=err.diff(dim=1,prepend=torch.zeros_like(err[:,:1])).norm(dim=-1)
    vals=torch.stack([distance.mean(),distance.median(),distance.quantile(.95),step.mean()])
    mean,median,p95,delta=vals.tolist()
    return dict(mean=mean,median=median,p95=p95,step=delta,score=mean+.2*p95+.5*delta)


@torch.no_grad()
def validate(net,data,arms=CANDIDATES):
    net.eval()
    results={}
    for arm in arms:
        pred=[]
        for chunk in range(0,len(data['truth']),16):
            scene=data_h.sequence(data,ids=slice(chunk,chunk+16))
            pred.append(net(scene,arm)[0])
        results[arm]=score_table(torch.cat(pred),data['truth'])
    net.train()
    return results


def space_loss(space,features,bank,geometry,match,plane):
    coef,_=space.geometry(features)
    _,flags=space.match(bank)
    # Include both the desk support and the empirical reliability of correspondences.
    fit=F.smooth_l1_loss((coef-geometry)/space.scale,torch.zeros_like(coef),beta=.06)
    labels=torch.stack([match,plane],-1)
    quality=F.binary_cross_entropy_with_logits(flags.float(),labels)
    return 4*fit+.5*quality


def step_loss(net,batch,arm):
    truth=batch['truth']
    xy,logit,flags,_,_,q=net(batch,arm)
    e=xy-truth
    velocity=e.diff(dim=1,prepend=torch.zeros_like(e[:,:1]))
    d=e.detach().norm(dim=-1)
    quality=F.binary_cross_entropy_with_logits(logit,(d<5.).float())
    position=F.smooth_l1_loss(e,torch.zeros_like(e),reduction='none').mean(-1)
    change=F.smooth_l1_loss(velocity,torch.zeros_like(e),reduction='none').mean(-1)
    position=(position*(1.+.3*batch['loop'])).mean()+.1*position[:,-1].mean()
    motion=(change*(.5+.3*batch['stationary'])).mean()
    matching=F.binary_cross_entropy_with_logits(flags.float(),torch.stack([batch['match'],batch['plane']],-1))
    loss=position+motion+.2*matching+.1*quality
    if arm=='H5i':
        loss=loss+.5*F.smooth_l1_loss(q,batch['motion'].cumsum(1))
    return loss,d.mean()


def optimizer(model,graph):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=torch.tensor(.0003,device='cuda') if graph else .0003,
                             weight_decay=.001,fused=True,capturable=graph)


def update(loss,opt,net):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
    opt.step()


def iteration(net,opt,source,ids,stage,t,arm):
    if stage==1:
        ix,ticks=ids
        loss=space_loss(net.space,source['visual'][ix,ticks],source['bank'][ix,ticks-1],
                        source['geometry'][ix,ticks],source['match'][ix,ticks-1],source['plane'][ix,ticks-1])
        err=loss.detach()
    else:
        batch=data_h.sequence(source,t,ids)
        loss,err=step_loss(net,batch,arm)
    update(loss,opt,net)
    return err.detach()


class Graphs:
    """One capture per fixed shape and head. Replay on new random indices at every update."""
    def __init__(self,enabled):
        self.enabled=enabled
        self.count={}
        self.graphs={}

    def run(self,net,opt,source,indices,stage,t,arm):
        key=(stage,t,arm)
        n=self.count.get(key,0)
        self.count[key]=n+1
        if not self.enabled or n<3:
            return iteration(net,opt,source,indices,stage,t,arm)
        if key not in self.graphs:
            g=torch.cuda.CUDAGraph()
            fixed=indices.clone()
            with torch.cuda.graph(g):
                value=iteration(net,opt,source,fixed,stage,t,arm)
            self.graphs[key]=(g,fixed,value)
        graph,fixed,value=self.graphs[key]
        fixed.copy_(indices)
        graph.replay()
        return value


def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def json_write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def wait_for(out,split,n):
    start=time.time()
    for sub in ('visual','tracks','plane_exact'):
        files=out/sub/split
        while len(list(files.glob('group_????.npz')))<n:
            if time.time()-start>3600:
                raise TimeoutError(files)
            time.sleep(4)


def train(out,seed,pilot=False,steps=DEFAULT_STEPS,graph=True,shared=None):
    vision_g.prepare()
    device='cuda'
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    target=out/('pilot' if pilot else f'seed_{seed}')
    target.mkdir(parents=True,exist_ok=True)
    if not pilot and (target/'selection.json').exists():
        raise FileExistsError(target)
    net=create(seed,device)
    opt=optimizer(net,graph)
    split='pilot' if pilot else 'train'
    start=time.time()
    n=32 if pilot else 1024
    shared={} if shared is None else shared
    def load(name,count):
        if name not in shared:
            wait_for(out,name,count)
            shared[name]=data_h.dataset(out,name,count,device)
        return shared[name]
    data=load(split,n)
    val=data if pilot else None
    rng=np.random.default_rng(seed)
    history=[]
    if pilot:
        steps=(192,128,384,96)
    print('Start',target,steps,'on',len(data['start']),flush=True)
    before=validate(net,data_h.sequence(data,ids=slice(0,32)))
    print('Initial sample',[(a,round(v['mean'],2)) for a,v in before.items()])
    best={}
    for stage,length in enumerate(steps,1):
        net.zero_grad(set_to_none=True)
        graphs=Graphs(graph)
        if stage==2:
            net.space.calibrate.requires_grad_(False)
            net.space.scene.requires_grad_(False)
            opt=optimizer(net,graph)
            if not pilot:
                val=load('val',128)
        if stage==4 and not pilot:
            extended=load('trainlong',64)
        then=time.time()
        total=0.
        if stage==1:
            picks=np.stack([rng.integers(n,size=(length,128)),rng.integers(1,97,size=(length,128))],1)
        else:
            picks=rng.integers(n,size=(length,8))
        picks=torch.as_tensor(picks,device=device)
        for i in range(1,length+1):
            ids=picks[i-1]
            if stage==1:
                source,t,arm=data,1,'env'
            else:
                source=data
                if stage==2:
                    t=16 if i<=length//2 else 48
                    arm=('H2','H2','H5n','H2','H3')[i%5]
                elif stage==3:
                    t=48 if i<=length//3 else 96
                    arm=('H3','H4','H5n','H5i','H2','H4')[i%6]
                else:
                    t=96
                    if not pilot and i%3:
                        source,t=extended,240
                        ids=ids[:4]%len(source['start'])
                    arm=('H4','H2','H3','H5n','H5i')[i%5]
            ramp=min(i/max(1,min(100,length//5)),1.)
            rate=(3.e-5 if stage==4 else 3.e-4)*ramp*(.12+.88*.5*(1+math.cos(math.pi*i/length)))
            if graph:
                opt.param_groups[0]['lr'].fill_(rate)
            else:
                opt.param_groups[0]['lr']=rate
            err=graphs.run(net,opt,source,ids,stage,t,arm)
            total=total+err.detach()
            if i%250==0 or i==length:
                val_now=float(total/(i%250 or 250))
                total=0.
                if not math.isfinite(val_now):
                    raise ValueError(f'Nonfinite stage {stage}, step {i}')
                row=dict(stage=stage,update=i,training=val_now,seconds=round(time.time()-then,2))
                if stage>=2 and (i==length or i%1000==0):
                    stats=validate(net,val)
                    row['validation']=stats
                    if stage>=3 and (i>=length//2 or stage==4):
                        for a,d in stats.items():
                            if a not in best or d['score']<best[a]['score']:
                                best[a]=dict(d,stage=stage,update=i)
                                save(target/(a+'.pt'),net.state_dict())
                history.append(row)
                print(seed,stage,i,round(val_now,3),row['seconds'],
                      [round(d['mean'],2) for d in row.get('validation',{}).values()],flush=True)
                json_write(target/'history.json',history)
        save(target/f'stage_{stage}.pt',net.state_dict())
    for a in CANDIDATES:
        best[a]['sha256']=body_f.digest(target/(a+'.pt'))
    winner=min(CANDIDATES,key=lambda a:best[a]['score'])
    spec=dict(seed=seed,steps=steps,sources=vision_g.sources(),winner=winner,best=best,
              pilot=pilot,initial=before,elapsed=time.time()-start,
              parameters=sum(p.numel() for p in net.parameters()),peak_mb=torch.cuda.max_memory_allocated()/2**20)
    json_write(target/'selection.json',spec)
    if not pilot and seed==SEEDS[0]:
        json_write(out/'locked.json',spec)
    print('Locked',winner,spec['elapsed'],spec['peak_mb'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=paths.OUT)
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--eager',action='store_true')
    p.add_argument('--all-seeds',action='store_true')
    a=p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        shared={}
        for seed in (SEEDS if a.all_seeds and not a.pilot else (a.seed,)):
            train(a.out,seed,a.pilot,graph=not a.eager,shared=shared)
            torch.cuda.empty_cache()
