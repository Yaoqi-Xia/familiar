"""007-O2 frozen placement support ablation on 64 procedural clips.

Run python -B -m experiments.007_spatial_memory.refs_o from the project root.
Every arm sees the same chart, initial H3 calibration and prescribed motion.
Analytic image targets are read only after predictions for the step.
"""
import copy
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from runtime import geometry, localization, spatial_map, behavior
from . import scene_o, smooth_m6, wide_m5


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o/refs.json'
ARMS = 'ABCD'


def weighted(x, y, weights, initial, chart):
    """Refit the accepted consensus with plane confidence and bounded residuals.

    The original gate must succeed first. Return its fit if the weighted
    candidate would lose coverage or map the viewport across a horizon.
    """
    ref = wide_m5.ref
    delta = ref.norm(ref.project(initial, x)-y)
    keep = delta < 2.
    if keep.sum() < 10:
        return initial
    w = weights[keep]*np.maximum(0., 1.-(delta[keep]/2.)**2)**2
    center = np.array([319.5,179.5])
    a = np.column_stack(((x[keep]-center)/320., np.ones(len(w))))
    b = (y[keep]-center)/320.
    # Two equations per normalized correspondence with h[2,2] fixed to 1.
    design = np.zeros((len(w),2,8))
    design[:,0,:3], design[:,1,3:6] = a,a
    design[:,:,6:] = -b[:,:,None]*a[:,None,:2]
    root = np.sqrt(w)[:,None]
    params,_,rank,_ = np.linalg.lstsq((design*root[:,:,None]).reshape(-1,8),
                                       (b*root).ravel(),rcond=None)
    if rank < 8:
        return initial
    basis = np.array([[320.,0.,center[0]],[0.,320.,center[1]],[0.,0.,1.]])
    h = basis @ np.r_[params,1.].reshape(3,3) @ np.linalg.inv(basis)
    if not np.isfinite(h).all() or h[2,2] <= .18:
        return initial
    h /= h[2,2]
    agree = x[ref.norm(ref.project(h,x)-y)<2.]
    if (len(agree)<max(10,.60*len(x)) or (np.ptp(agree,axis=0)<[160,100]).any()
            or cv2.contourArea(cv2.convexHull(agree.astype('f'))) < 16000.):
        return initial
    change = h @ np.linalg.inv(chart)
    corners = ref.project(change,ref.GRID)
    if ((ref.GRID @ change[2,:2]+change[2,2] <= .18).any() or
            not np.isfinite(corners).all() or (corners < -1280.).any() or (corners > 1920.).any()):
        return initial
    return h


def stats(samples):
    a = np.asarray(samples)
    return dict(steps=len(a),mean_px=float(a[:,0].mean()),p95_px=float(np.percentile(a[:,0],95)),
                jumps=int((a[:,1]>20.).sum()),accepted=float(a[:,2].mean()),
                confirmed=float(a[:,3].mean()),longest_miss_s=float(a[:,4].max()),
                allowed=float(a[:,5].mean()),return_px=float(a[149::150,0].mean()))


def run_scene(base, predictor, scene):
    rgb = scene.frame(0)['rgb']
    base.reset(rgb, scene.click, 0.)
    bank = base.stream.bank
    obs = predictor.infer(rgb)
    grid = spatial_map.SpatialMap()
    ready = grid.update(obs.depth,obs.K,base.matrix(),np.zeros(2),0.,obs.normal)
    x,y = bank.points.astype(int).T
    retain = grid.support[y,x]
    density = cv2.boxFilter(grid.support.astype('f'),-1,(9,9))[y,x]
    weights = .15 + .85*density
    # Each shadow owns a fresh stabilizer. The shared bank and desk are read only.
    shadows = {}
    for key in 'BCD':
        shadow = copy.copy(base)
        shadow.stream = copy.copy(base.stream)
        shadow.stream.filter = smooth_m6.Stabilizer()
        shadows[key] = shadow
    if ready:
        shadows['C'].texture = int((bank.texture & retain).sum())
    records = {arm: [] for arm in ARMS}
    last = {arm: np.zeros(2) for arm in ARMS}
    for step in range(1,151):
        frame = scene.frame(step)
        motion = np.array([6.*min(step,150-step)/75., 0.])
        base.observe(frame['rgb'],step/15.)
        predictions = {'A':base.locate(motion)}
        transforms = dict.fromkeys('BCD', (base.wide,base.valid))
        if ready:
            xy, ok = bank.read(cv2.cvtColor(frame['rgb'],cv2.COLOR_RGB2GRAY),base.chart)
            mask = ok & retain
            transforms['C'] = wide_m5.fit(bank.points[mask],xy[mask],base.chart)
            if base.valid:
                transforms['D'] = (weighted(bank.points[ok],xy[ok],weights[ok],base.wide,base.chart),True)
        for arm,shadow in shadows.items():
            shadow.chart,shadow.support,shadow.weak,shadow.stamp = base.chart,base.support,base.weak,base.stamp
            shadow.wide,shadow.valid = transforms[arm]
            predictions[arm] = shadow.locate(motion)
        if predictions['A'] != predictions['B']:
            raise AssertionError('Passive B changed the M6-D prediction')
        p = frame['H']@np.r_[motion,1.]
        target = p[:2]/p[2]
        for arm,row in predictions.items():
            residual = row['D']-target
            allowed = row['quality'] in ('good','fair') and behavior.fits(row['D'],row['size'])
            records[arm].append((np.linalg.norm(residual),np.linalg.norm(residual-last[arm]),
                                 row['accepted'],row['confirmed'],row['age'],allowed))
            last[arm] = residual
    result = dict(index=scene.index,case=scene.case,seed=scene.seed,plane=bool(ready),
                  reason=grid.reason,refs=base.texture,kept=shadows['C'].texture,
                  arms={arm:stats(records[arm]) for arm in ARMS})
    return result, records


def main():
    start = perf_counter()
    base = localization.Localizer()
    predictor = geometry.Geometry()
    report = dict(protocol='15 Hz, 6 L out at 5 seconds and back at 10, scripted through props, no motion gating',
                  labels='All 150 post-click steps per clip, including occlusions. A and B checked equal.',
                  arms=dict(A='007N M6-D', B='passive MoGe', C='desk-only fixed references',
                            D='weighted accepted consensus using local support coverage'),
                  fallback='Use unchanged A on invalid placement support',
                  allowed='Good or fair and inside framing. No obstacle, operator or radial constraints.',
                  clips=[], groups={})
    totals = {name:{arm:[] for arm in ARMS} for name in ('dynamic','camera','all')}
    try:
        with scene_o.Studio() as studio:
            for index in range(160,224):
                with scene_o.Scene(index,studio=studio) as scene:
                    result,records = run_scene(base,predictor,scene)
                    report['clips'].append(result)
                    for group in (scene.case,'all'):
                        for arm in ARMS:
                            totals[group][arm].extend(records[arm])
                    if index%4==3 or index==160:
                        print('O2',index,round(perf_counter()-start,1),'s',flush=True)
    finally:
        predictor.close()
    for group,data in totals.items():
        clips = [c for c in report['clips'] if group in ('all',c['case'])]
        report['groups'][group] = dict(clips=len(clips),planes=sum(c['plane'] for c in clips),
                                       arms={arm:stats(data[arm]) for arm in ARMS})
    report['elapsed_seconds'] = perf_counter()-start
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(OUT,report['groups']['all'])


if __name__ == '__main__':
    main()
