"""007-K1/K2. Train only existing H3 layers, selecting on H validation sequences."""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import agent_h, body_f, data_h, projection_k as k, runtime_h, train_h, tracks_h, vision_g
else:
    import agent_h, body_f, data_h, projection_k as k, runtime_h, train_h, tracks_h, vision_g

K1 = 5000
K2 = 3000


def head(net, stage):
    return net.space.calibrate if stage == 1 else net.correct


def freeze(net, stage):
    net.requires_grad_(False)
    part = head(net, stage)
    part.requires_grad_(True)
    return sum(x.numel() for x in part.parameters())


def train_step(net, data, points, ids, t, click):
    features = data['visual'][ids,t]
    true = data['geometry'][ids,t]
    delta = points[None] - data['world_cm'][ids,t,None]
    m,_ = net.space.geometry(features)
    error, keep = k.point_errors(click[ids,t],delta,true,m)
    per = F.smooth_l1_loss(error,torch.zeros_like(error),beta=2.,reduction='none').mean(-1)
    pixel = ((per*keep).sum(-1) / keep.sum(-1).clamp_min(1)).mean()
    aux = F.smooth_l1_loss((m-true)/net.space.scale,torch.zeros_like(m),beta=.06)
    return pixel + 2*aux


@torch.no_grad()
def score(net, val, points, stage):
    if stage == 2:
        return train_h.validate(net,val,arms=['H3'])['H3']
    estimate = net.space.geometry(val['visual'][:,0])[0]
    delta = points[None] - val['world_cm'][:,0,None]
    error, keep = k.point_errors(val['start'],delta,val['geometry'][:,0],estimate)
    errs = error.norm(dim=-1)[keep]
    mean,p95 = errs.mean().item(), errs.quantile(.95).item()
    return dict(mean=mean,p95=p95,score=mean+.2*p95)


def run_stage(net, short, extended, val, target, seed, stage, steps):
    params = freeze(net, stage)
    part = head(net, stage)
    points = k.grid(net.center.device)
    click = torch.cat((short['start'][:,None],short['truth']),1)
    rng = np.random.default_rng([seed,stage])
    opt = torch.optim.AdamW(part.parameters(),lr=.0002,weight_decay=.001,fused=True)
    path = target / ('projection.pt' if stage == 1 else 'correction.pt')
    history = []
    initial = score(net,val,points,stage)
    start = time.perf_counter()
    print('Stage',stage,'parameters',params,'initial',initial)
    best = None
    net.train()
    running = 0.
    every = min(250,steps)
    if stage == 1:
        picks = rng.integers(len(short['start']),size=(steps,128))
        ticks = rng.integers(short['visual'].shape[1],size=picks.shape)
        ticks[:,:32] = 0
        ticks = torch.as_tensor(ticks,device=points.device)
    else:
        picks = rng.integers(len(short['start']),size=(steps,16))
    picks = torch.as_tensor(picks,device=points.device)
    for i,ids in enumerate(picks,1):
        opt.zero_grad(set_to_none=True)
        rate = (.00025 if stage==1 else .00008) * min(1.,i/75) * (.55+.45*math.cos(math.pi*i/steps))
        opt.param_groups[0]['lr'] = rate
        if stage==1:
            loss = train_step(net,short,points,ids,ticks[i-1],click)
        else:
            long_batch = i%4 == 0
            src = extended if long_batch else short
            ix = ids[:4] % len(src['start']) if long_batch else ids
            batch = data_h.sequence(src,ids=ix)
            loss,_ = train_h.step_loss(net,batch,'H3')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(part.parameters(),1.)
        opt.step()
        running = running + loss.detach()
        if i%every == 0 or i == steps:
            metrics = score(net,val,points,stage)
            train_mean = float(running)/(i%every or every)
            running = 0.
            if not math.isfinite(train_mean+metrics['score']):
                raise ValueError((i,train_mean,metrics))
            row = dict(update=i,train=train_mean,val=metrics,seconds=time.perf_counter()-start)
            if best is None or metrics['score'] < best['val']['score']:
                best = row
                train_h.save(path,part.state_dict())
            history.append(row)
            print(f"{stage}/{i} loss={train_mean:.4f} val={metrics['mean']:.4f} p95={metrics['p95']:.3f} "
                  f"best={best['update']} time={row['seconds']:.1f}s")
            train_h.json_write(target/f'stage_{stage}.json',history)
    part.load_state_dict(torch.load(path,map_location=points.device,weights_only=True))
    net.eval().requires_grad_(False)
    return dict(initial=initial,best=best,parameters=params,updates=steps,sha256=body_f.digest(path))


def restore(folder,arm,device):
    if arm not in ('A','B','C','D'):
        raise ValueError(arm)
    net = runtime_h.restore(tracks_h.OUT,'H3',device)
    if arm == 'A':
        return net
    lock = json.loads((folder/'lock.json').read_text())
    base = json.loads((tracks_h.OUT/'locked.json').read_text())['best']['H3']['sha256']
    if lock['h3'] != base or lock['pilot']:
        raise ValueError('Mismatched H3 or pilot model')
    for stage,name in enumerate(['projection','correction'],1):
        if stage == 2 and arm != 'D':
            break
        path = folder/(name+'.pt')
        if body_f.digest(path)!=lock[name]['sha256']:
            raise ValueError(path)
        head(net,stage).load_state_dict(torch.load(path,map_location=device,weights_only=True))
    if arm == 'C':
        # Preserve the old confidence read for diagnostics only. No pixel residual.
        net.correct[-1].weight[:2].zero_()
        net.correct[-1].bias[:2].zero_()
    return net


def train(seeds,pilot):
    vision_g.prepare()
    device = 'cuda'
    start = time.perf_counter()
    print('Reading existing observations and label archives')
    short = k.development('pilot' if pilot else 'train',device)
    extended = short if pilot else k.development('trainlong',device)
    val = short if pilot else k.development('val',device)
    print(len(short['start']),len(extended['start']),len(val['start']),'loaded',time.perf_counter()-start)
    for seed in seeds:
        torch.manual_seed(seed)
        folder = k.OUT/('pilot' if pilot else f'seed_{seed}')
        folder.mkdir(parents=True,exist_ok=True)
        if not pilot and (folder/'lock.json').exists():
            raise FileExistsError(folder)
        net = runtime_h.restore(tracks_h.OUT,'H3',device)
        h3 = json.loads((tracks_h.OUT/'locked.json').read_text())['best']['H3']['sha256']
        lock = dict(seed=seed,pilot=pilot,h3=h3)
        for stage, name in enumerate(['projection','correction'],1):
            lock[name] = run_stage(net,short,extended,val,folder,seed,stage,
                                   12 if pilot else (K1 if stage == 1 else K2))
        lock['peak_tensor_mb'] = torch.cuda.max_memory_allocated()/2**20
        train_h.json_write(folder/'lock.json',lock)
        print('Locked',folder,lock['peak_tensor_mb'],'MiB')
        if not pilot:
            for arm in 'ABCD':
                restored = restore(folder,arm,device)
                print('validation',arm,score(restored,val,None,2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=[70801])
    args = parser.parse_args()
    train(args.seeds,args.pilot)
