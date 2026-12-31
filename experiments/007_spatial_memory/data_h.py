"""Join cached RGB observations, separate labels and explicit action sequences."""
from pathlib import Path
import numpy as np
import torch

if __package__:
    from . import tracks_h as paths
else:
    import tracks_h as paths


CENTER = np.array([319.5,179.5],dtype='f')
INPUTS = ('visual','bank','motion','chart','start','cue','reference')
TARGETS = ('truth','match','geometry','stationary','loop','plane')


def key_indices(info):
    """Carry the latest verified visual read until another view is accepted."""
    age = info[:,2].astype(int)
    idx = np.arange(1,len(age)+1)
    return np.r_[0,idx-age][np.maximum.accumulate(np.where(age>0,idx,0))]


def assemble(desc, grid, tracks, info, short, long, click, actions):
    n=len(actions)
    ids = key_indices(info)
    prev = (tracks[:,:,:2]-CENTER)/200.
    d = (tracks[:,:,2:4]-tracks[:,:,:2])/12.
    cues = info.copy()
    cues[:,1] /= 6.
    cues[:,2] /= 96.
    cues[:,3] = (info[:,2]>=24)
    # 32 local measurements. Historical view indices are causal and only select cached imagery.
    bank = np.concatenate([prev,d,tracks[:,:,4:],grid[:-1].reshape(n,32,12)],2)
    return dict(visual=desc,bank=bank,motion=actions,chart=np.stack([short,long],1),
                start=click,cue=cues,reference=ids.astype(np.int64))


def targets(H, tracks, xy, actions):
    # Simulator-only labels. Never assemble these for the live model.
    inv=np.linalg.inv(H)
    zinv=(inv[:,2,:2]@CENTER)+inv[:,2,2]
    h=H.copy()
    h[:,:2] -= CENTER[None,:,None]*H[:,2:3]
    m=h[:,:,:2].transpose(0,2,1)*zinv[:,None,None]*.01
    point=np.concatenate([tracks[:,:,:2],np.ones_like(tracks[:,:,:1])],2)
    metric = point@inv[:-1].transpose(0,2,1)
    pred=metric@H[1:].transpose(0,2,1)
    err=np.linalg.norm(pred[:,:,:2]/np.maximum(pred[:,:,2:],.01)-tracks[:,:,2:4],axis=2)
    good=(err<2.) & (tracks[:,:,4]>.5)
    stationary=np.linalg.norm(actions,axis=-1)<1.e-6
    loop=(np.linalg.norm(xy[1:]-xy[0],axis=-1)<3.) & (np.linalg.norm(actions.cumsum(0),axis=1)<1.)
    return dict(truth=xy[1:],match=good,geometry=m.reshape(len(m),6),
                stationary=stationary,loop=loop)


def sample(out, split, i, erase=False, supervision=True):
    with np.load(paths.path(out/'visual'/split,i)) as f:
        desc,grid=f['desc'],f['grid']
    with np.load(paths.path(out/'tracks'/split,i)) as f:
        prefix = 'erase_' if erase else ''
        track,info,short,long,delta=[f[k] for k in ('tracks',prefix+'info','short',prefix+'long','delta')]
    with np.load(paths.source(split,i)) as f:
        xy=f['xy']
        if xy.ndim==3:
            xy=xy[3]
        actions=f['actions']
        labels=targets(f['H'],track,xy,actions) if supervision else {}
    inputs=assemble(desc,grid,track,info,short,long,xy[0],actions)
    mask_path=paths.path(out/'plane_exact'/split,i)
    if supervision:
        with np.load(mask_path) as f:
            labels['plane']=f['desk']
            labels['match']=labels['plane'] & (track[:,:,4]>.5) & labels['match']
    if erase:
        mid=len(actions)//2
        inputs['reference'][mid:] = np.maximum(inputs['reference'][mid:],mid)
    return dict(**inputs,**labels,delta=delta)


def stack(rows,device,keys=INPUTS):
    return {k:torch.as_tensor(np.stack([r[k] for r in rows]),device=device,
                dtype=torch.long if k=='reference' else torch.float32) for k in keys}


def sequence(data, length=None, ids=None):
    if ids is None:
        ids=slice(None)
    if length is None:
        return {k:v[ids] for k,v in data.items()}
    return {k:v[ids] if k=='start' else v[ids,:length+int(k in ('visual','geometry'))]
            for k,v in data.items()}


def dataset(out,split,count,device):
    assert split in ('train','pilot','val','trainlong')
    keys=INPUTS+TARGETS
    parts=[]
    for i in range(0,count,64):
        rows=[sample(out,split,j) for j in range(i,min(i+64,count))]
        parts.append(stack(rows,device,keys))
    return {k:torch.cat([piece[k] for piece in parts]) for k in keys}
