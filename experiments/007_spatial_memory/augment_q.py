"""007-Q training-only paths on immutable static 007-P scenes.

Simulator geometry selects requests offline and never becomes a feature.
"""
from collections import Counter
from math import atan2, cos, hypot, pi, sin
from pathlib import Path

import numpy as np

from .scene_p import BASE, CASES, LIMIT, Prop, R, SPEED, STEPS, TURN, transition


ROOT = Path(__file__).resolve().parents[2] / 'runs/007_spatial_memory'
SOURCE = ROOT / 'world_p/data/train'
DEST = ROOT / 'world_q/extra.npz'


def direction(angle):
    return np.array([cos(angle),sin(angle)])


def detour(prop, side, offset):
    """Enter a safe ring, follow it to the opposite side and clear the prop."""
    center = np.array([prop.x,prop.y])
    angle = atan2(prop.y,prop.x)
    # The octagonal half-ring needs a minimum clearance at chord midpoints.
    radius = (prop.rx if prop.round else hypot(prop.rx,prop.ry)) + R + offset
    path = [center-radius*direction(angle+side*i*pi/8) for i in range(9)]
    path.append(center+(radius+.45)*direction(angle))
    return path


def episode(bounds, props, seed, target=None, path=None):
    rng = np.random.default_rng(seed)
    pos = np.zeros((STEPS+1,3))
    action = np.zeros((STEPS,3))
    out = np.zeros((STEPS,5))
    pos[0,2] = rng.uniform(-pi,pi)
    turns = int(rng.integers(2,7))
    sign = rng.choice([-1.,1.])
    waypoint = 0
    goal = target
    for t in range(STEPS):
        p = pos[t,:2]
        theta = pos[t,2]
        if path is not None and waypoint<len(path):
            goal = path[waypoint]
            if hypot(*(goal-p))<.001:
                waypoint += 1
                if waypoint<len(path):
                    goal = path[waypoint]
        if path is not None and waypoint==len(path):
            # Turn and move back along the safe exit segment.
            goal = path[-2]
        if target is not None:
            if t and out[t-1,3:].any():
                away = atan2(*(p-target)[::-1]) + rng.uniform(-.6,.6)
                goal = p + rng.uniform(.2,.65)*direction(away)
            elif hypot(*(goal-p))<.001:
                goal = target
        if t<turns or (path is not None and waypoint==len(path) and t>=STEPS-4):
            action[t,2] = sign*TURN
        elif target is None and path is None:
            # Free desk. Include alternating arcs, a reversal and an in-place spin.
            action[t] = (0.,0. if 24<=t<30 else (.18 if t<24 else -.18),
                         sign*TURN*(1. if t<30 else -1.))
        else:
            dx,dy = goal-p
            bearing = atan2(dy,dx)
            heading = (bearing-pi/2-theta+pi)%(2*pi)-pi
            action[t,:2] = min(SPEED,hypot(dx,dy))*direction(bearing-theta)
            action[t,2] = max(-TURN,min(TURN,heading)) if hypot(dx,dy)>.001 else 0.
        pos[t+1],out[t] = transition(pos[t],action[t],bounds,props)
        if path is not None and out[t,3:].any():
            return None
    if path is not None and hypot(*(path[-1]-pos[-1,:2]))>.46:
        return None
    return pos,action,out


def samples(index,bounds,props):
    kind = CASES[index%8]
    if kind in ('camera','dynamic'):
        return
    seed = 16*(BASE['train']+index)
    if kind=='plane':
        yield 'free',episode(bounds,props,seed)
        return
    if kind=='edge':
        left,right,near,far = bounds
        goal = min(([left-1,0],[right+1,0],[0,near-1],[0,far+1]),key=lambda x:hypot(*x))
        yield 'edge',episode(bounds,props,seed,target=np.asarray(goal))
        return
    for j,prop in enumerate(props):
        yield 'approach',episode(bounds,props,seed+4*j,target=np.array([prop.x,prop.y]))
        for i,side in enumerate((-1,1)):
            path = detour(prop,side,.11+.05*((index+i)%4))
            data = episode(bounds,props,seed+4*j+i+1,path=path)
            if data is not None:
                yield 'detour',data


def main():
    rows,ids = [],[]
    counts = Counter()
    for i in range(LIMIT['train']):
        if CASES[i%8] in ('camera','dynamic'):
            continue
        with np.load(SOURCE/f'{i:04d}.npz') as data:
            if int(data['seed'])!=BASE['train']+i or data['frame'].any():
                raise ValueError(f'Expected a static training scene at {i}')
            props = [Prop(*p) for p in data['props']]
            for kind,row in samples(i,data['bounds'],props):
                rows.append(row)
                ids.append(i)
                counts[kind] += 1
    pos,act,out = [np.asarray(x,dtype='f') for x in zip(*rows)]
    assert np.isfinite(pos).all() and np.isfinite(act).all() and np.isfinite(out).all()
    events = out[:,:,3:].sum(-1)>0
    new = events & ~np.pad(events[:,:-1],((0,0),(1,0)))
    print(counts,'scenes',len(set(ids)),'rows',len(ids),'steps',len(ids)*STEPS,
          'turns_in_place',int(((np.linalg.norm(act[:,:,:2],axis=-1)==0)&(act[:,:,2]!=0)).sum()),
          'new_contacts_and_edges',(new[...,None]*out[:,:,3:]).sum((0,1)).tolist())
    DEST.parent.mkdir(exist_ok=True,parents=True)
    temp = DEST.with_suffix('.npz.part')
    with temp.open('wb') as stream:
        np.savez(stream,scene=np.asarray(ids,dtype=np.int64),pos=pos,action=act,outcome=out)
    temp.replace(DEST)
    print(DEST,DEST.stat().st_size,'bytes')


if __name__=='__main__':
    main()
