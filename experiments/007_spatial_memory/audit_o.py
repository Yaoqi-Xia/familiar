"""Offline upper-bound audit for the 64 stationary single- and two-prop scenes.

Run python -B -m experiments.007_spatial_memory.audit_o after the 007-O main run.
This renders only frame zero per scene. All dynamic outcomes come from the locked
benchmark except an additional controller trace on this frozen observed map.
"""
import heapq
import json
from pathlib import Path

import cv2
import numpy as np

from runtime import behavior
from runtime.spatial_map import MID, SIZE, STEP, SpatialMap, _footprint
from .scene_o import Studio, Scene


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o'
GOAL = MID+round(6/STEP)
GRID = (np.stack(np.meshgrid(np.arange(SIZE),np.arange(SIZE)),axis=-1)-MID)*STEP
RADIUS = np.sum(GRID**2,axis=-1)<=36.
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))


def reach(mask):
    """Four-connected shortest path and straight line on the center grid."""
    free = (mask&RADIUS).astype('uint8')
    straight = bool(free[MID,MID:GOAL+1].all())
    length = None
    if free[MID,MID] and free[MID,GOAL]:
        reached = np.zeros_like(free)
        reached[MID,MID] = 1
        for i in range(1,int(free.sum())+1):
            frontier = cv2.dilate(reached,CROSS)&free
            if frontier[MID,GOAL]:
                length = i*STEP
                break
            if np.array_equal(frontier,reached):
                break
            reached = frontier
    return dict(straight=straight,connected=length is not None,shortest_4way_l=length,
                goal_free=bool(free[MID,GOAL]),reachable_within_12_6_l=length is not None and length<=12.6)


def cleared(mask):
    return cv2.erode(mask.astype('uint8'),_footprint(),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def route_bound(mask):
    """Diagnostic length only. Allow diagonals if both side cells are free."""
    free = mask&RADIUS
    if not free[MID,MID] or not free[MID,GOAL]:
        return None
    dist = np.full(free.shape,np.inf)
    dist[MID,MID] = 0.
    queue = [(0.,MID,MID)]
    directions = [(dr,dc,STEP*np.hypot(dr,dc)) for dr in (-1,0,1)
                  for dc in (-1,0,1) if dr or dc]
    while queue:
        cost,r,c = heapq.heappop(queue)
        if cost>dist[r,c]:
            continue
        if (r,c)==(MID,GOAL):
            return float(cost)
        for dr,dc,length in directions:
            if (free[r+dr,c+dc] and free[r+dr,c] and free[r,c+dc]
                    and cost+length<dist[r+dr,c+dc]):
                dist[r+dr,c+dc] = cost+length
                heapq.heappush(queue,(cost+length,r+dr,c+dc))
    return None


def trace(m,h):
    """Exercise the production motion controller on the placement mask only."""
    body = behavior.Body(6)
    body.key('route')
    poses = [np.zeros(2)]
    contacts = changes = 0
    last = 0
    det = abs(np.linalg.det(h))

    def project(pos):
        p = h[:,:2]@pos+h[:,2]
        return p[:2]/p[2],np.sqrt(det/p[2]**3)

    for _ in range(135):
        body.tick(1/15.,'good',project,allow=m.allow)
        contacts += int(body.contact)
        if body._side:
            changes += int(last*body._side<0)
            last = body._side
        poses.append(body.pos.copy())
        if np.linalg.norm(body.pos-[6.,0.])<.05:
            break
    points = np.stack(poses)
    return dict(reached=bool(np.linalg.norm(points[-1]-[6.,0.])<.05),
                max_x=float(points[:,0].max()),travel_l=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
                contacts=contacts,side_changes=changes)


def audit(s):
    f = s.frame(0)
    h = f['H']
    m = SpatialMap()
    if not m.update(f['depth'],f['K'],h,[0.,0.],0.):
        raise ValueError(f'Oracle plane failed at {s.index}')
    truth = s.truth(0,GRID)==1
    q = GRID@h[:,:2].T+h[:,2]
    x,y = np.moveaxis(np.rint(q[:,:,:2]/np.maximum(q[:,:,2:],.1)).astype(int),2,0)
    in_frame = (q[:,:,2]>.1)&(x>=0)&(x<640)&(y>=0)&(y<360)
    exposed = in_frame&(f['label'][y.clip(0,359),x.clip(0,639)]==1)
    # Keep the same silhouette margins as the running body.
    uv = q[:,:,:2]/np.maximum(q[:,:,2:],.1)
    size = np.sqrt(abs(np.linalg.det(h))/np.maximum(q[:,:,2],.1)**3)
    fits = ((uv[:,:,0]>.76*size+3)&(uv[:,:,0]<636-.76*size)&
            (uv[:,:,1]>1.36*size+3)&(uv[:,:,1]<356-.56*size))
    masks = dict(truth=cleared(truth),framed=cleared(truth&in_frame)&fits,
                 exposed=cleared(truth&exposed)&fits,observed=m.walkable,display=m.walkable&fits)
    result = {key:reach(mask) for key,mask in masks.items()}
    frozen = trace(m,h)
    original = json.loads((OUT/'main'/f'{s.index:03d}.json').read_text(encoding='utf8'))['arms']['oracle']
    return dict(index=s.index,group='single' if s.case=='single' else 'narrow' if s.index%2 else 'wide',
                display_8way_l=route_bound(masks['display']),
                masks=result,controller=frozen,oracle_reached=original['reached'],
                oracle_success=original['success'],oracle_max_x=original['max_x'])


def group(cases):
    result = dict(n=len(cases))
    for key in cases[0]['masks']:
        metrics = [r['masks'][key] for r in cases]
        result[key] = {metric:sum(m[metric] for m in metrics)
                       for metric in ('straight','connected','goal_free','reachable_within_12_6_l')}
    missed = [r for r in cases if not r['oracle_reached'] and r['masks']['display']['connected']]
    result.update(oracle_success=sum(r['oracle_success'] for r in cases),
                  oracle_reached=sum(r['oracle_reached'] for r in cases),
                  frozen_reached=sum(r['controller']['reached'] for r in cases),
                  reach_disagreements=sum(r['controller']['reached']!=r['oracle_reached'] for r in cases),
                  connected_but_missed=len(missed),
                  missed_with_8way_le_12_2_l=sum(r['display_8way_l']<=12.2 for r in missed),
                  missed_8way_l_median=float(np.median([r['display_8way_l'] for r in missed])) if missed else None,
                  missed_with_short_route=sum(r['masks']['display']['reachable_within_12_6_l'] for r in missed),
                  missed_travel_l_median=float(np.median([r['controller']['travel_l'] for r in missed])) if missed else None,
                  missed_max_x_median=float(np.median([r['controller']['max_x'] for r in missed])) if missed else None,
                  missed_side_changes_median=float(np.median([r['controller']['side_changes'] for r in missed])) if missed else None)
    return result


def main():
    rows = []
    with Studio() as studio:
        for i in range(32,96):
            with Scene(i,studio=studio) as s:
                rows.append(audit(s))
    groups = {name:group([r for r in rows if r['group']==name]) for name in ('single','wide','narrow')}
    report = dict(groups=groups,episodes=rows,notes=[
        'All 64 scenes are static. Use exact synthetic depth and projection at placement. No learned inference.',
        'Truth is exact analytic desk membership at 0.25 L cell centers after the 0.65 L clearance kernel. Framed adds sensor and avatar bounds. Exposed also requires the projected center sample to hit the visible desk.',
        'Observed uses the actual spatial map with exact depth and intrinsics. Display intersects it with avatar bounds. Sampling, support and occlusion rules can differ from exposed.',
        'Reachability uses four-connected grid centers and radius <=6 L. This is a feasibility diagnostic. It does not simulate the controller or imply a path at continuous resolution.',
        '12.6 L equals nominal 9 s of outbound travel at 1.4 L/s before holds or steering. The four-way length may overstate the continuous minimum.',
        'A separate 8-way diagnostic on the display mask requires both adjacent side cells on every diagonal step. 12.2 L fits the nominal travel budget even after a 0.27 s initial look. This diagnostic never drives the controller.',
        'Oracle outcomes are read from the archived run. The trajectory and side changes replay the same controller from the placement map held fixed, without recentering. No choices or thresholds are tuned.'
    ])
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(groups,indent=2))


if __name__=='__main__':
    main()
