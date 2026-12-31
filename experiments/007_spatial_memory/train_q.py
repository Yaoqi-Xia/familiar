"""007-Q. Match the observed features at the next actual support and forward point."""
import argparse
import json
import time
import torch
from torch.nn import functional as F

from runtime.world_q import OUT,WorldQ,image_input
from .dataset_q import Data,SIZES,PILOT


def transition_loss(pred,target,anchor,valid,paired):
    err = (pred-target).square().mean(-1)
    ref = (anchor-target).square().mean(-1)
    scale = valid.sum().clamp_min(1)
    mse = (err*valid).sum()/scale
    identity = (ref*valid).sum()/scale
    loss = mse
    if paired:
        n = len(target)//2
        # Both members have the same history, but outcomes need not differ.
        alt = target[:n].roll(n//2,0)
        separation = (alt-target[:n]).square().mean(-1)
        both = valid[:n]*valid[:n].roll(n//2,0)*(separation>.002)
        negative = (pred[:n]-alt).square().mean(-1)
        violation = F.relu(.5*separation+err[:n]-negative)
        loss = loss+(violation*both).sum()/both.sum().clamp_min(1.)
    return loss,mse,identity


def objective(net,data,b,k,weights,train):
    ids,pos,cmd,y,prev,t = data.window(b,k,train)
    h = data.h[ids]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        # Only two observed frames reach the predictor. Target batches use
        # separate GroupNorm activations and never update running statistics.
        v = data.x.index_select(0,ids[:,:2].flatten())
        field,e = net.observe(v,pos[:,:2].reshape(-1,3))
        state = None
        keep = t>0
        if train:
            good = torch.rand(b,device=t.device)>.12
            if k==1:
                good[b//4:b//2] = good[:b//4]
            keep = keep&good
        for i in (0,1):
            state,stencil = net.receive(e[i::2],field[i::2],h[:,i],pos[:,i],prev[:,i,:3],
                       prev[:,i,3:].amax(1),torch.ones_like(t),state)
            if i==0:
                state = state*keep[:,None]
        raw,pred = net.simulate(e[1::2],field[1::2],h[:,1],pos[:,1],state,stencil,cmd)
        with torch.no_grad():
            if net.arm!='E':
                dest = pos[:,2:].reshape(-1,3)
                future = data.x.index_select(0,ids[:,2:].flatten())
                if net.local:
                    fmap = net.encoder[:3](image_input(future,dest,net.arm=='A'))
                    target = net.neighborhood(fmap,h[:,2:].reshape(-1,3,3),dest,True)
                    target = target.view(b,k,2,32)
                else:
                    _,obs = net.observe(future,dest)
                    target = obs.float().reshape_as(pred)
    realized = y[:,:,:3]/net.unit
    motion = F.smooth_l1_loss(raw[:,:,:3],realized,beta=.15)
    risk = F.binary_cross_entropy_with_logits(raw[:,:,3:],y[:,:,3:],pos_weight=weights)
    loss = risk+motion*2
    if net.local:
        anchor = stencil[:,:,4].detach()[:,None]
        valid = (target.square().mean(-1)>.1).float()
        aux,mse,identity = transition_loss(pred.float(),target,anchor,valid,k==1)
        # Keep the forecast term comparable at 1, 4 and 8 steps. Use the
        # no-change error as a detached scale, with a floor for still scenes.
        loss = loss+.15*aux/(identity.detach()+.01)
    elif net.arm=='B':
        mse = F.mse_loss(pred.float(),target)
        identity = (target-e[1::2,None].detach()).square().mean()
        loss = loss+.5*mse
    else:
        mse = identity = loss.new_zeros(())
    xy = (raw[:,:,:2]*.25-y[:,:,:2]).norm(dim=2).mean()
    deg = (raw[:,:,2]-realized[:,:,2]).abs().mean()*15
    return loss,torch.stack([loss,mse,risk,xy,deg,identity]).detach()


def optimize(net,train,val,arm,stage,b,steps,interval,patience,log,path,meta):
    k = (1,4,8)[stage-1]
    lr = (.0004,.00016,.00008)[stage-1]
    optim = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,capturable=True,fused=True)
    groups = [list(net.parameters())]
    weights = torch.tensor([1.4,2.4],device='cuda')
    def update():
        optim.zero_grad(set_to_none=True)
        loss,metrics = objective(net,train,b,k,weights,True)
        loss.backward()
        for group in groups:
            torch.nn.utils.clip_grad_norm_(group,1.)
        optim.step()
        return metrics
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start = time.perf_counter()
    with torch.cuda.stream(stream):
        for _ in range(4):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sample = update()
    best,miss = float('inf'),0
    last = time.perf_counter()
    prev = 4
    for step in range(5,steps+1):
        graph.replay()
        if step%interval and step!=steps:
            continue
        torch.cuda.synchronize()
        ms = 1000*(time.perf_counter()-last)/(step-prev)
        net.eval()
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(815)
            metrics = torch.stack([objective(net,val,b,k,weights,False)[1]
                                   for _ in range(16)]).mean(0).tolist()
        net.train()
        score = metrics[2]+4*metrics[3]+metrics[4]/15
        if not torch.isfinite(sample).all().item() or not 0<=score<100:
            raise ArithmeticError(metrics)
        elapsed = time.perf_counter()-start
        improve = score<best*.995
        record = dict(stage=stage,step=step,seconds=elapsed,ms=ms,val=metrics,score=score,
                      saved=improve,allocated_mb=torch.cuda.max_memory_allocated()/1e6)
        log.write(json.dumps(record)+'\n')
        log.flush()
        print(path.stem,stage,step,round(elapsed,1),'s',round(ms,2),'ms',
              'val',*[round(x,4) for x in metrics],round(record['allocated_mb']),'MB',
              '*' if improve else '',flush=True)
        if improve:
            best,miss = score,0
            tmp = path.with_suffix('.tmp')
            torch.save(dict(**meta,state=net.state_dict(),record=record),tmp)
            tmp.replace(path)
        else:
            miss += 1
        if miss>=patience:
            break
        last,prev = time.perf_counter(),step
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--models',nargs='+',default=['C_72001'])
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--steps',nargs=3,type=int,default=[1800,600,300])
    p.add_argument('--interval',type=int,default=150)
    p.add_argument('--patience',type=int,default=4)
    args = p.parse_args()
    assert args.batch%4==0 and min(args.steps)>4
    torch.set_num_threads(2)
    folder = OUT/('pilot' if args.pilot else 'models')
    folder.mkdir(exist_ok=True,parents=True)
    train,val = (Data(split,args.pilot) for split in ('train','val'))
    for name in args.models:
        arm,seed = name.split('_')
        torch.manual_seed(int(seed))
        torch.cuda.reset_peak_memory_stats()
        net = WorldQ(arm).to('cuda',memory_format=torch.channels_last)
        meta = dict(arm=arm,seed=int(seed),params=sum(p.numel() for p in net.parameters()),
                    sizes=PILOT if args.pilot else SIZES,steps=args.steps,batch=args.batch)
        print(meta,flush=True)
        with (folder/f'{name}.jsonl').open('w') as log:
            for stage,steps in enumerate(args.steps,1):
                optimize(net,train,val,arm,stage,args.batch,steps,args.interval,args.patience,
                         log,folder/f'{name}.pt',meta)
        del net
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
