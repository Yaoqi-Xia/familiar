"""007-P held-out tests. All models receive identical windows, with no future observations."""
import argparse
import json
import math
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F

from runtime.world_p import OUT,load_world
from .dataset_p import Corpus,advance
from .scene_p import CASES,transition
from .scene_o import Prop


def binary(y,p):
    y,p = y>.5,p>=.5
    tp,fp,fn = int((y&p).sum()),int((~y&p).sum()),int((y&~p).sum())
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn))


def score(y,p):
    hit = y[:,3:].any(1)
    pred = (p[:,3:]>=.5).any(1)
    xy = np.linalg.norm(y[:,:2]-p[:,:2],axis=1)
    theta = abs(np.degrees(y[:,2]-p[:,2]))
    return dict(n=len(y),xy=float(xy.mean()),p95=float(np.percentile(xy,95)),
                deg=float(theta.mean()),angle95=float(np.percentile(theta,95)),
                accuracy=float((hit==pred).mean()),
                balanced=float(((hit&pred).sum()/max(1,hit.sum())+
                                (~hit&~pred).sum()/max(1,(~hit).sum()))/2),
                contact=binary(y[:,3],p[:,3]),edge=binary(y[:,4],p[:,4]))


def spawn_pairs():
    # Build two distinct valid prior paths which end at the same point with
    # identical final yaw and last movement (a stop). No labels go to the model.
    index,axes = [],[]
    for i in range(256):
        with np.load(OUT/f'data/test/{i:04d}.npz') as d:
            geom = [] if CASES[i%8]=='dynamic' else [Prop(*p) for p in d['props']]
            bounds = d['bounds']
        for a in np.arange(8)*math.pi/8:
            v = np.array([math.cos(a),math.sin(a)])
            if all(not any(transition((0,0,0),[*w,0],bounds,geom)[1][3:]) for w in (v,-v)):
                index.append(i)
                axes.append(v)
                break
    return index,axes


def spawn(data,model,body,pairs):
    idx,axes = pairs
    s = torch.tensor(idx,device=data.device)
    direction = torch.tensor(np.array(axes),device=data.device,dtype=torch.float)
    commands = data.branch_action[s,0]
    events = []
    for sign in (-1,1):
        p = torch.cat([direction*sign,torch.zeros_like(direction[:,:1])],1)
        step = -p*.25
        hidden = None
        for i in range(6):
            now = p*max(0,1-i*.25)
            crop = data.crops(s,0,now,body)
            e = model.encode(crop)
            hidden = model.state(model.read(e),now[:,2],step if 1<=i<=4 else step*0,
                                 now[:,2],now[:,2]+1,hidden)
        _,r = model.predict(e.repeat_interleave(9,0),hidden.repeat_interleave(9,0),commands.flatten(0,1))
        events.append(model.effect(r)[:,3:])
    diff = abs(events[1]-events[0])
    return dict(scenes=len(idx),mean_absolute_pp=100*float(diff.mean()),
                p95_max_pp=100*float(diff.amax(1).quantile(.95)),
                decision_flip=float(((events[1]>=.5)!=(events[0]>=.5)).any(1).float().mean()))


def trajectories(net,data,body,start,count,records):
    # Recurrent state advances once for each observed step. Rollout calls never
    # update this history. Truth is used only for past feedback and scoring.
    s = torch.arange(start,start+count,device=data.device).repeat_interleave(4)
    j = torch.arange(4,device=data.device).repeat(count)
    poses,y,actions = data.pos[s,j],data.outcome[s,j],data.action[s,j]
    count_before = F.pad((y[:,:,3:].sum(-1)>0).int().cumsum(1),(1,0))
    add = lambda key,v:records[key].append(v)
    hidden = None
    observations,states = [],[]
    for t in range(49):
        img = data.crops(s,t,poses[:,t],body)
        env = net.encode(img)
        z = net.read(env)
        if t:
            mask = F.avg_pool2d(img[:,3:],16).flatten(1)
            def errors(val):
                return ((env-val).square().mean(-1)*mask).sum(1)/mask.sum(1).clamp_min(1)
            add('latent',torch.stack([errors(pred),errors(last),errors(permuted),
                                       (net.read(pred)-z).square().mean(1),
                                       (last_z-z).square().mean(1),mask.mean(-1)],1))
        if t==48:
            break
        last,last_z = env,z
        prev = y[:,t-1] if t else torch.zeros_like(y[:,0])
        angle = poses[:,t,2]
        ones = torch.ones_like(angle)
        hidden = net.state(z,angle,prev[:,:3],prev[:,3:].amax(1),ones,hidden)
        cold = net.state(z,angle,prev[:,:3],prev[:,3:].amax(1),ones)
        blind = net.state(z.roll(4,0),angle,prev[:,:3],prev[:,3:].amax(1),ones)
        observations.append(env)
        states.append(hidden)
        pred,raw = net.predict(env,hidden,actions[:,t])
        permuted,wrong = net.predict(env,hidden,actions[:,t].roll(1,0))
        _,reset = net.predict(env,cold,actions[:,t])
        _,scramble = net.predict(env.roll(4,0),blind,actions[:,t])
        add('one',torch.stack([y[:,t],net.effect(raw),net.effect(wrong),
                               net.effect(reset),net.effect(scramble),prev],1))
        add('category',s%8)
        add('move',actions[:,t])
        add('unseen',count_before[:,t]==0)
        add('state',z)
        if t%8==0 and t<=32:
            effect = net.rollout(env,hidden,angle,actions[:,t:t+16])
            predicted = poses[:,t]
            for l in range(1,17):
                predicted = advance(predicted,effect[:,l-1])
                if l in (1,4,8,16):
                    add(f'end{l}',predicted-poses[:,t+l])
    # Nine actions at the identical observation and memory (no simulated retries).
    si = s[::4]
    jj,tt = data.branch_index[si].reshape(-1,2).unbind(1)
    rows = 4*torch.arange(count,device=data.device).repeat_interleave(8)+jj
    e = torch.stack(observations)[tt,rows]
    h = torch.stack(states)[tt,rows]
    a = data.branch_action[si].reshape(-1,9,3)
    y = data.branch_outcome[si].reshape(-1,9,5)
    _,raw = net.predict(e.repeat_interleave(9,0),h.repeat_interleave(9,0),a.flatten(0,1))
    add('branch',torch.stack([y,net.effect(raw).reshape_as(y)],1))


@torch.inference_mode()
def evaluate(path,data,pairs):
    model,view = load_world(path,data.device)
    records = defaultdict(list)
    for i in range(0,data.n,32):
        chunk = defaultdict(list)
        trajectories(model,data,view!='A',i,32,chunk)
        for k,v in chunk.items():
            records[k].append(torch.cat(v).cpu())
    r = {k:torch.cat(v).numpy() for k,v in records.items()}
    y,p,wrong,cold,scramble,prev = r['one'].transpose(1,0,2)
    a = r['move']
    nominal = np.zeros_like(y)
    nominal[:,:3] = a
    b,bp = r['branch'].transpose(1,0,2,3)
    hit = b[:,:,3:].any(2)
    guess = (bp[:,:,3:]>=.5).any(2)
    mixed = hit.any(1)&(~hit).any(1)
    error,copy,shuffle,ez,cz,coverage = r['latent'].mean(0).tolist()
    carry = nominal.copy()
    carry[:,3:] = prev[:,3:]
    carry[prev[:,3:].any(1),:2] = 0
    out = dict(name=path.stem,one=score(y,p),action_shuffled=score(y,wrong),
               repeat_last_block=score(y,carry),
               memory_reset=score(y,cold),shuffled_rgb_reset=score(y,scramble),nominal=score(y,nominal),
               latent=dict(loss=error,copy=copy,shuffled=shuffle,improvement=1-error/max(copy,1e-12),
                           shuffle_rise=shuffle/max(error,1e-12)-1,code=ez,copy_code=cz,
                           code_std=float(r['state'].std(0).mean()),coverage=coverage),
               branches=score(b.reshape(-1,5),bp.reshape(-1,5)),
               directions=score(b[:,3:].reshape(-1,5),bp[:,3:].reshape(-1,5)),
               mixed_states=int(mixed.sum()),all_nine_correct=float((hit==guess).all(1).mean()),
               mixed_all_correct=float((hit[mixed]==guess[mixed]).all(1).mean()),
               by_case={},horizon={},slices={})
    if pairs is not None:
        out['spawn'] = spawn(data,model,view!='A',pairs)
    stop = np.linalg.norm(a[:,:2],axis=1)<1e-6
    rotate = abs(a[:,2])>1e-6
    for key,mask in [('turn',stop&rotate),('both',~stop&rotate),('back',a[:,1]<0),
                     ('first_free_history',~prev[:,3:].any(1)),('repeated_block',prev[:,3:].any(1)),
                     ('before_any_contact',r['unseen'])]:
        out['slices'][key] = score(y[mask],p[mask])
    for i,c in enumerate(CASES):
        mask = r['category']==i
        out['by_case'][c] = score(y[mask],p[mask])
    for k in [1,4,8,16]:
        delta = r[f'end{k}']
        angle = abs(np.rad2deg(np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))))
        xy = np.linalg.norm(delta[:,:2],axis=1)
        out['horizon'][k] = dict(n=len(xy),xy=float(xy.mean()),deg=float(angle.mean()),
                               p95=float(np.percentile(xy,95)),angle95=float(np.percentile(angle,95)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',nargs='+')
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    folder = OUT/('pilot' if args.pilot else 'models')
    geo = args.models[0].startswith('F_')
    data = Corpus('test',64 if args.pilot else 256,geo)
    pairs = None if args.pilot else spawn_pairs()
    for name in args.models:
        assert geo==name.startswith('F_')
        result = evaluate(folder/f'{name}.pt',data,pairs)
        (folder/f'{name}.json').write_text(json.dumps(result,indent=2))
        print(name,'xy',*[round(v['xy'],4) for v in result['horizon'].values()],
              'one',result['one'],'latent',result['latent'],flush=True)


if __name__=='__main__':
    main()
