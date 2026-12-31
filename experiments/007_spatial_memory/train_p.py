"""007-P. Train paired views on identical indexed simulator windows."""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from runtime.world_p import World, OUT, D
from .dataset_p import Corpus

SIZES = {'train':1024,'val':128,'test':256}
PILOT = {'train':128,'val':32,'test':64}


def sigreg(x,axis):
    # Monte Carlo slices, characteristic function distance from N(0,1).
    direction = F.normalize(torch.randn((D,32),device=x.device),dim=0)
    v = (x.float()@direction).unsqueeze(-1)*axis
    normal = (-.5*axis.square()).exp()
    diff = (v.cos().mean(0)-normal).square()+v.sin().mean(0).square()
    return (diff*normal).sum(-1).mean()


def objective(net,data,b,k,view,arm,weights,axis,train):
    memory = net.gru is not None
    h = int(memory)
    crop,ang,prev,commands,truth,t = data.batch(b,k,view!='A',h)
    length = 1+h+k
    valid = F.avg_pool2d(crop[:,3:],16).reshape(b,length,64)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        obs = net.encode(crop).reshape(b,length,64,D)
        z = net.read(obs.flatten(0,1)).view(b,length,D)
        state = None
        keep = (t>0)
        if memory and train:
            keep = keep & (torch.rand(b,device=t.device)>.15)
        for i in range(h+1):
            state = net.state(z[:,i],ang[:,i],prev[:,i,:3],prev[:,i,3:].amax(1),
                              torch.ones_like(t),state)
            if i<h:
                state = state*keep[:,None]
        p = obs[:,h]
        angle = ang[:,h]
        latent,outputs = [],[]
        for i in range(k):
            p,raw = net.predict(p,state,commands[:,i],probe=arm in ('D','J'))
            latent.append(p)
            outputs.append(raw)
            if i+1<k:
                if arm=='J':
                    # The readout cannot influence representation learning, even
                    # indirectly through the next imagined state.
                    effect = F.pad(commands[:,i],(0,2))
                else:
                    effect = net.effect(raw.detach() if arm=='D' else raw)
                angle = angle+effect[:,2]
                state = net.state(net.read(p),angle,effect[:,:3],effect[:,3:].amax(1),
                                  torch.ones_like(angle),state)
        raw = torch.stack(outputs,1).float()
        future = torch.stack(latent,1)
        pred_z = net.read(future.flatten(0,1)).view(b,k,D)
    target = obs[:,h+1:].float()
    mask = valid[:,h+1:]
    distance = (future.float()-target).square().mean(-1)
    latent_loss = (distance*mask).sum()/mask.sum().clamp_min(1.)
    latent_loss = latent_loss+.1*F.mse_loss(pred_z.float(),z[:,h+1:].float())
    if train and not net.direct:
        latent_loss = latent_loss+sigreg(z[:,h],axis)+sigreg(obs[:,h,::4].reshape(-1,D),axis)
    delta = F.smooth_l1_loss(raw[:,:,:3],truth[:,:,:3]/net.unit,beta=.2)
    risk = F.binary_cross_entropy_with_logits(raw[:,:,3:],truth[:,:,3:],pos_weight=weights)
    xy = (raw[:,:,:2]*.25-truth[:,:,:2]).norm(dim=2).mean()
    angle_err = (raw[:,:,2]-truth[:,:,2]/net.unit[2]).abs().mean()*15
    loss = delta*2+risk
    if arm in ('D','J'):
        loss = latent_loss+loss
    elif not net.direct:
        loss = loss+.5*latent_loss
    return loss,torch.stack([loss,latent_loss,risk,xy,angle_err,z[:,h].float().std(0).mean()]).detach()


def optimize(net,train,val,arm,view,stage,b,steps,interval,patience,log,path,meta):
    k = 1 if stage==1 else 4
    lr = .0003 if stage==1 else .0001
    optim = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,capturable=True,fused=True)
    groups = [list(net.parameters())]
    if arm=='J':
        groups = [[p for n,p in net.named_parameters() if not n.startswith('result.')],
                  list(net.result.parameters())]
    weights = torch.tensor([2.,4.],device='cuda')
    axis = torch.arange(.5,3.1,.5,device='cuda')
    def update():
        optim.zero_grad(set_to_none=True)
        loss,metrics = objective(net,train,b,k,view,arm,weights,axis,True)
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
            metrics = torch.stack([objective(net,val,b,k,view,arm,weights,axis,False)[1]
                                   for _ in range(32)]).mean(0).tolist()
        net.train()
        # D uses representation prediction only. No control target selects its checkpoint.
        score = metrics[1] if arm in ('D','J') else metrics[2]+4*metrics[3]+metrics[4]/15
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--models',nargs='+',default=['B_E_71001'])
    parser.add_argument('--steps',type=int,nargs=2,default=[10000,10000])
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--interval',type=int,default=400)
    parser.add_argument('--patience',type=int,default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sizes = PILOT if args.pilot else SIZES
    folder = OUT/('pilot' if args.pilot else 'models')
    folder.mkdir(parents=True,exist_ok=True)
    geo = args.models[0].startswith('F_')
    train = Corpus('train',sizes['train'],geo)
    val = Corpus('val',sizes['val'],geo)
    for name in args.models:
        view,arm,seed = name.split('_')
        assert arm in ('B','C','D','E','J') and view in ('A','B','F') and (view=='F')==geo
        torch.manual_seed(int(seed))
        torch.cuda.reset_peak_memory_stats()
        config = dict(memory=arm in ('D','E','J'),direct=arm=='B')
        net = World(**config).to('cuda',memory_format=torch.channels_last)
        meta = dict(view=view,arm=arm,seed=int(seed),args=config,steps=args.steps,sizes=sizes,
                    params=sum(p.numel() for p in net.parameters()))
        print(meta,flush=True)
        with (folder/f'{name}.jsonl').open('w') as log:
            for stage,steps in enumerate(args.steps,1):
                if steps:
                    optimize(net,train,val,arm,view,stage,args.batch,steps,
                             args.interval,args.patience,log,folder/f'{name}.pt',meta)
        del net
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
