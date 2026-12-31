"""Held-out Q evaluation. Keep the recorded P test order and action sequences."""
import argparse
from collections import defaultdict
import json
import numpy as np
import torch

from runtime.world_q import OUT,advance,load_q
from .dataset_q import Data
from .evaluate_p import score
from .scene_p import CASES


def in_frame(H,p):
    a = p[:,2]
    xy = torch.stack((p[:,:2],p[:,:2]+torch.stack((-a.sin(),a.cos()),1)),1)
    uvw = torch.nn.functional.pad(xy,(0,1),value=1.)@H.transpose(1,2)
    x,y,w = uvw.unbind(2)
    return (w>.01)&(x>=0)&(x<640*w)&(y>=0)&(y<360*w)


def distance(code,anchor,shuffled,target,nominal=None,inside=None):
    # Per-example mean over valid queries (foot, forward) or full-map tokens.
    valid = target.square().mean(-1)>.1
    if inside is not None:
        valid = valid&inside
    values = [code,anchor,shuffled]
    if nominal is not None:
        values.append(nominal)
    def err(v):
        return ((v-target).square().mean(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    return torch.stack([*(err(x) for x in values),valid.float().mean(-1)],-1)


def summarize_distance(values):
    ok = values[:,-1]>0
    avg = values[ok].astype('float64').mean(0)
    loss,copy,wrong = avg[:3]
    stats = dict(error=loss,copy=copy,wrong=wrong,valid_fraction=float(values[:,-1].mean()),
                 improvement=1-loss/max(copy,1.e-10),shuffle_rise=wrong/max(loss,1.e-10)-1)
    if len(avg)==5:
        stats.update(nominal=avg[3],gain_over_nominal=1-loss/max(avg[3],1.e-10))
    return stats


def sequence(net,data,first,n):
    out = defaultdict(list)
    def add(k,tensor):
        out[k].append(tensor)
    s = torch.arange(first,first+n,device=data.device)
    row = torch.arange(4*first,4*(first+n),device=data.device)
    ids = data.id[s].repeat_interleave(4,0)
    poses,y,cmd = data.pos[row],data.outcome[row],data.action[row]
    hits = y[:,:,3:].amax(-1)>.5
    history = torch.nn.functional.pad(hits.int().cumsum(1),(1,0))
    state = None
    frames,states,stencils = [],[],[]
    for t in range(49):
        idx = ids[:,t]
        H,p = data.h[idx],poses[:,t]
        field,env = net.observe(data.x.index_select(0,idx),p)
        if t and net.arm!='E':
            target = net.neighborhood(field,H,p,True).squeeze(2) if net.local else env
            add('latent',distance(pred,anchor,wrong,target,nominal,in_frame(H,p) if net.local else None))
        if t==48:
            break
        prev = y[:,t-1] if t else torch.zeros_like(y[:,0])
        state,stencil = net.receive(env,field,H,p,prev[:,:3],prev[:,3:].amax(1),
                                    torch.ones_like(p[:,0]),state)
        frames.append(env)
        states.append(state)
        stencils.append(stencil)
        request = cmd[:,t]
        raw,glob,code = net.imagine(env,state,stencil,request)
        changed = request.roll(1,0)
        perm,gl,loc = net.imagine(env,state,stencil,changed)
        pred,wrong,anchor = (code,loc,stencil[:,:,4]) if net.local else (glob,gl,env)
        # Analytic diagnostic only. Use the current image's features and a full
        # requested move even if the simulator would stop short of the target.
        nominal = net.neighborhood(field,H,advance(p,request),True).squeeze(2) if net.local else None
        add('step',torch.stack([y[:,t],net.effect(raw),net.effect(perm),prev],1))
        add('cmd',request)
        add('new',history[:,t]==0)
        add('case',s.repeat_interleave(4)%8)
        if t<=32 and t%8==0:
            raw_seq,_ = net.simulate(env,field,H,p,state,stencil,cmd[:,t:t+16])
            effects = net.effects(raw_seq)
            point = p
            for j in range(16):
                point = advance(point,effects[:,j])
                if j+1 in (1,4,8,16):
                    add(f'h{j+1}',point-poses[:,t+j+1])
    # Each set of nine has one observed state, identical GRU history, same new
    # RGB frame and nine independently simulated destinations. No predicted
    # branch writes to the next observed state.
    j,t = data.branch_index[s].reshape(-1,2).unbind(1)
    rid = torch.arange(n,device=data.device).repeat_interleave(8)*4+j
    req = data.branch_action[s].flatten(0,2)
    result = data.branch_outcome[s].flatten(0,2)
    def gather(seq):
        return torch.stack(seq)[t,rid].repeat_interleave(9,dim=0)
    e,a,near = map(gather,(frames,states,stencils))
    raw,glob,code = net.imagine(e,a,near,req)
    add('branch',torch.stack([result,net.effect(raw)],1))
    if net.local:
        future = advance(poses[rid,t].repeat_interleave(9,0),result)
        at = ids[rid,t+1].repeat_interleave(9)
        target = []
        for i in range(0,len(at),128):
            sub = at[i:i+128]
            pose = future[i:i+128]
            f,_ = net.observe(data.x.index_select(0,sub),pose)
            target.append(net.neighborhood(f,data.h[sub],pose,True).squeeze(2))
        # Rotate only the six translations by three positions to compare
        # opposite directions. All plans see identical input and history.
        def moving(v):
            return v.reshape(-1,9,2,32)[:,3:]
        changed = moving(code).roll(3,1)
        active = in_frame(data.h[at],future).reshape(-1,9,2)[:,3:]
        add('paired',distance(moving(code),moving(near[:,:,4]),changed,
                              moving(torch.cat(target)),inside=active).flatten(0,1))
    return {k:torch.cat(v).cpu().numpy() for k,v in out.items()}


@torch.inference_mode()
def evaluate(path,data):
    net = load_q(path,data.device)
    chunks = [sequence(net,data,first,16) for first in range(0,data.n,16)]
    r = {k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    y,p,wrong,prev = r['step'].transpose(1,0,2)
    b,bp = r['branch'].transpose(1,0,2)
    actual = b[:,3:].any(-1).reshape(-1,9)
    judged = (bp[:,3:]>=.5).any(-1).reshape(-1,9)
    mixed = actual[:,3:].any(1)&(~actual[:,3:]).any(1)
    moving = np.arange(len(b))%9>=3
    result = dict(name=path.stem,one=score(y,p),wrong_command=score(y,wrong),
                  branches=score(b,bp),directions=score(b[moving],bp[moving]),
                  mixed_states=int(mixed.sum()),mixed_all_correct=float((actual[mixed]==judged[mixed]).all(1).mean()),
                  horizon={},slices={},by_case={})
    if 'latent' in r:
        assert len(r['latent'])==len(y)
        result['latent'] = summarize_distance(r['latent'])
    if 'paired' in r:
        result['paired_latent'] = summarize_distance(r['paired'])
    stationary = np.linalg.norm(r['cmd'][:,:2],axis=1)<1.e-6
    rotate = np.abs(r['cmd'][:,2])>1.e-6
    for name,mask in [('no_prior_block',r['new']),('previous_free',~prev[:,3:].any(1)),
                      ('turn',stationary&rotate),('walk_turn',~stationary&rotate),
                      ('moving',~stationary),('blocked',y[:,3:].any(1))]:
        result['slices'][name] = score(y[mask],p[mask])
        if 'latent' in r:
            result['slices'][name]['latent'] = summarize_distance(r['latent'][mask])
    for i,name in enumerate(CASES):
        mask = r['case']==i
        result['by_case'][name] = score(y[mask],p[mask])
        if 'latent' in r:
            result['by_case'][name]['latent'] = summarize_distance(r['latent'][mask])
    for k in (1,4,8,16):
        delta = r[f'h{k}']
        xy = np.linalg.norm(delta[:,:2],axis=1)
        deg = abs(np.rad2deg(np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))))
        result['horizon'][k] = dict(n=len(delta),xy=float(xy.mean()),p95=float(np.percentile(xy,95)),
                                    deg=float(deg.mean()),deg95=float(np.percentile(deg,95)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',nargs='+')
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    data = Data('test',args.pilot)
    folder = OUT/('pilot' if args.pilot else 'models')
    for name in args.models:
        result = evaluate(folder/f'{name}.pt',data)
        (folder/f'{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print(name,'xy',*[round(v['xy'],5) for v in result['horizon'].values()],
              'first',result['slices']['no_prior_block']['contact']['recall'],
              'directions',result['directions']['accuracy'],'latent',result.get('latent'),flush=True)


if __name__=='__main__':
    main()
