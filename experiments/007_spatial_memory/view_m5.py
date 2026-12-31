"""Frozen per-frame projection at a tracked physical desk origin, in body lengths."""
import argparse
import json
import time
import numpy as np
import torch

if __package__:
    from . import base_m, prepare_j, scale_i as geo, tracks_h as paths, vision_g
else:
    import base_m, prepare_j, scale_i as geo, tracks_h as paths, vision_g


OUT = paths.ROOT/'view_m5'
SPLITS = base_m.SPLITS


def transform(h,point):
    """Apply one chart per query, with M0's original chart guards."""
    p = (h[...,:2]@np.asarray(point,float)[...,None])[...,0]+h[...,2]
    return (p[...,:2]/np.maximum(.18,p[...,2:])).clip(-1280.,1920.)


def project_at(m,origin,travel,fallback):
    """Center a per-L projection at a tracked origin, then move in desk axes.

    Incoming maps use the scale set on frame zero. Their optical center changes
    relative to the desk, so the inverse is evaluated at the CURRENT birth pixel.
    """
    a,b,c,d,e,f = np.moveaxis(np.asarray(m,float),-1,0)
    x,y = np.moveaxis(np.asarray(origin,float)-geo.CENTER,-1,0)
    det = a*e-b*d
    # Inverse depth of the tracked contact in the current centered chart.
    inv = ((a-x*c)*(e-y*f)-(b-y*c)*(d-x*f))/np.where(det<0,det,-1.)
    u,v = np.moveaxis(np.asarray(travel,float),-1,0)
    dz = c*u+f*v
    denominator = 1.+inv*dz
    valid = (det < -1.e-5)&(inv>.05)&(inv<5.)&(denominator>.2)
    delta = np.stack([a*u+d*v-x*dz,b*u+e*v-y*dz],-1)
    p = origin+delta*(inv/np.maximum(denominator,.2))[...,None]
    valid &= np.isfinite(p).all(-1)
    return np.where(valid[...,None],p,fallback),valid


def blend(a,b,support):
    """Bound large conflicting updates without training a confidence head."""
    # When the short chart is weak, give more weight to a plausible new estimate.
    difference = geo.norm(b-a)
    weight = np.where(np.asarray(support)>=10,.5,.75)/(1.+(difference/12.)**2)
    return a+(b-a)*weight[...,None],weight


def estimate(raw,click,chart,first,travel,m,support,single,single_ok,multi,multi_ok):
    """Causal channels only. The caller supplies the same unmodified M0 start and commands."""
    origin = transform(chart,click)
    b,ok = project_at(m,origin,travel,raw)
    c,weight = blend(raw,b,support)
    single_origin = np.where(single_ok[...,None],single,origin)
    multi_origin = np.where(multi_ok[...,None],transform(multi,click),origin)
    d,ds = project_at(m,single_origin,travel,b)
    f,fs = project_at(m,multi_origin,travel,b)
    new_start = np.where(multi_ok[...,None],transform(multi,first),raw)
    return dict(A=raw,B=b,C=c,D=d,F=f,G=new_start,B_ok=ok,C_weight=weight,
                D_accept=single_ok&ds,F_accept=multi_ok&fs,G_accept=multi_ok,
                A_origin=origin,D_origin=single_origin,F_origin=multi_origin)


def cache(net,split,i,device):
    root = prepare_j.OUT if split=='fresh' else paths.OUT
    with np.load(paths.path(root/'visual'/split,i)) as visual:
        desc = visual['desc'].astype('f')
    with np.load(prepare_j.source(split,i)) as z:
        commands = z['actions'].astype(float)/geo.NOMINAL
        seed = int(z['seed'])
    if desc.shape!=(len(commands)+1,198):
        raise ValueError((split,i,desc.shape))
    # Each cached descriptor is read from one clean RGB image, without a click or history.
    native = net.geometry(torch.as_tensor(desc,device=device)).cpu().numpy().astype(float)
    scale = geo.DISPLAY/geo.center_scale(native[0])
    m = native*scale
    travel = commands.cumsum(0)
    if not np.isfinite(m).all():
        raise ValueError('Invalid learned coefficients')
    paths.save(paths.path(OUT/'maps'/split,i),m=m,scale=scale,travel=travel,seed=seed)
    return len(commands)


@torch.inference_mode()
def run(device,splits):
    vision_g.prepare()
    net = base_m.load(device)
    lock = json.loads((paths.OUT/'locked.json').read_text())
    start = time.monotonic()
    for split in splits:
        count = prepare_j.COUNTS[split]
        n = sum(cache(net,split,i,device) for i in range(count))
        rec = dict(seed=lock['seed'],sha256=lock['best']['H3']['sha256'],
                   steps=n,clips=count,center_px=geo.DISPLAY)
        (OUT/'maps'/(split+'.json')).write_text(json.dumps(rec,indent=2))
        print(split,n,round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=SPLITS)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    run(args.device,args.splits)
