"""007-M0: the P1 raw path with a first-frame calibrator and no recurrent model."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn

if __package__:
    from . import agent_h, body_f, prepare_j, tracks_h as paths, scale_i as geo, vision_g
else:
    import agent_h, body_f, prepare_j, tracks_h as paths, scale_i as geo, vision_g

OUT = paths.ROOT/'local_m'
OLD = paths.ROOT/'perspective_l'
SPLITS = ('val','test','unseen','long','fresh')


class Calibrator(nn.Module):
    """Retain only the modules and buffers used by Space.geometry."""
    def __init__(self):
        super().__init__()
        space = agent_h.Space()
        self.scene = space.scene
        self.calibrate = space.calibrate
        self.register_buffer('prior', space.prior)
        self.register_buffer('scale', space.scale)

    def geometry(self, visual):
        return agent_h.Space.geometry(self, visual)[0]


def load(device='cuda'):
    spec = json.loads((paths.OUT/'locked.json').read_text())
    path = paths.OUT/f"seed_{spec['seed']}"/'H3.pt'
    if spec['sources']!=vision_g.sources() or body_f.digest(path)!=spec['best']['H3']['sha256']:
        raise ValueError('H3 lock mismatch')
    state = torch.load(path,map_location='cpu',weights_only=True)
    net = Calibrator()
    net.load_state_dict({k:state['space.'+k] for k in net.state_dict()})
    return net.eval().requires_grad_(False).to(device)


def input_row(split, i):
    root = prepare_j.OUT if split=='fresh' else paths.OUT
    with np.load(paths.path(root/'visual'/split,i)) as z:
        visual = z['desc'][0].astype('f')
    with np.load(paths.path(root/'tracks'/split,i)) as z:
        chart = z['short'].astype('f')
        support = np.rint(z['info'][:,0]*32).astype('i')
    with np.load(prepare_j.source(split,i)) as z:
        click = z['xy'][0]
        cmd = z['actions'].astype(float) / geo.NOMINAL
        seed = int(z['seed'])
        paired = int(z['pair'])>=0
    return dict(visual=visual, chart=chart, support=support, click=click,
                commands=cmd, seed=seed, paired=paired)


def paths_for(m, click, actions_l, chart):
    """All commands enter in L. Apply the same fixed-per-view adapter as P1."""
    scale = [geo.convert(cmd, a) for cmd, a in zip(actions_l,m.cpu().numpy(),strict=True)]
    steps = torch.as_tensor(np.stack([s[0] for s in scale]),device=m.device)
    q0 = agent_h.local_position(click, m)
    q = q0[:,None] + steps.cumsum(1)
    base = agent_h.project(q,m[:,None])
    xy = agent_h.apply_chart(chart,base)
    def include(x):
        return torch.cat([click[:,None],x],1).cpu().numpy()
    sizes = [geo.footprint(a,c,p,s[1]) for a,c,p,s in zip(m.cpu().numpy(),chart.cpu().numpy(),
             torch.cat([q0[:,None],q],1).cpu().numpy(),scale,strict=True)]
    return include(xy),include(base),sizes


def adjusted(split, i):
    # Separate diagnostic placement with a common end point. Supply only this click.
    with np.load(prepare_j.source(split,i)) as z:
        return geo.labels(z['H'],z['world'],True)['paired'][0]


def block(net, split, ids, device):
    items = [input_row(split,i) for i in ids]
    def tensor(data):
        return torch.as_tensor(np.stack(data),device=device,dtype=torch.float32)
    m = net.geometry(tensor([s['visual'] for s in items]))
    chart = tensor([s['chart'] for s in items])
    out = [dict(seed=s['seed'],chart=s['chart'],support=s['support']) for s in items]
    for paired in (False,True):
        ix = [k for k,s in enumerate(items) if not paired or s['paired']]
        if not ix:
            continue
        starts = tensor([adjusted(split,ids[k]) if paired else items[k]['click'] for k in ix])
        commands = [items[k]['commands'] for k in ix]
        xy,first,sizes = paths_for(m[ix],starts,commands,chart[ix])
        suffix = '_paired' if paired else ''
        for j,k in enumerate(ix):
            out[k]['M0'+suffix] = xy[j]
            out[k]['first'+suffix] = first[j]
            if not paired:
                out[k]['M0_size'] = sizes[j]
    return out


@torch.inference_mode()
def run(splits,device):
    vision_g.prepare()
    net = load(device)
    start = time.perf_counter()
    for split in splits:
        maxima = {}
        size = 1 if split=='long' else 16
        count = prepare_j.COUNTS[split]
        stats = dict(clips=count,steps=0,params=sum(p.numel() for p in net.parameters()),max_px=maxima)
        for offset in range(0,count,size):
            ids = range(offset,min(offset+size,count))
            rows = block(net,split,ids,device)
            for i,row in zip(ids,rows,strict=True):
                stats['steps'] += len(row['M0'])-1
                with np.load(paths.path(OLD/'pred'/split,i)) as old:
                    if old['seed']!=row['seed']:
                        raise ValueError('Archive mismatch')
                    for name,ref in (('M0','P1_raw'),('M0_paired','P1_raw_paired'),('M0_size','P1_size')):
                        if name not in row:
                            continue
                        err = np.abs(row[name]-old[ref])
                        diff = float((geo.norm(err) if err.ndim==2 else err).max())
                        if not np.isfinite(diff) or diff>=.005:
                            raise ValueError((split,i,name,diff))
                        maxima[name] = max(maxima.get(name,0.),diff)
                paths.save(paths.path(OUT/'base'/split,i),**row)
        print(split,stats,round(time.perf_counter()-start,1),'s')
        (OUT/'base'/(split+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=SPLITS)
    p.add_argument('--device',default='cuda')
    a = p.parse_args()
    run(a.splits,a.device)
