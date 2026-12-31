"""007-O5 first observation of all 256 evaluation scenes.

Run python -B -m experiments.007_spatial_memory.first_o from the project root.
The map is evaluated immediately on the placement image. There is no stale
result or camera shift between measurement and scoring in this control.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from runtime import localization, geometry, spatial_map
from .scene_o import Scene, Studio, CASES, COUNT


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o/first.json'


def evaluate(scene, model, worker, predictor):
    frame = scene.frame(0)
    job = worker.submit(predictor.infer, frame['rgb'])
    initial = model.reset(frame['rgb'], scene.click, 0.)
    h = model.matrix()
    obs = job.result()
    grid = spatial_map.SpatialMap()
    pos = np.zeros(2)
    valid = bool(grid.update(obs.depth, obs.K, h, pos, 0., obs.normal))
    tracking = initial['quality'] in ('good', 'fair')
    clear = bool(valid and grid.allow(pos,pos))
    # Scoring only. No simulator labels influence the estimation above.
    p = h[:, 2]
    offset = float(np.linalg.norm(p[:2]/p[2]-scene.click))
    x,y = np.rint(scene.click).astype(int)
    if offset > .01 or frame['label'][y,x] != 1:
        raise AssertionError(f'Invalid placement {scene.index} ({offset})')
    desk = frame['label'][::4,::4] == 1
    support = grid.support[::4,::4]
    angle = height = None
    if valid:
        angle = float(np.degrees(np.arccos(np.clip(frame['normal']@grid.plane[:3],-1.,1.))))
        values = np.abs(grid.heights[::4,::4][desk])
        values = values[np.isfinite(values)]
        if values.size:
            height = float(np.median(values))
    return dict(index=scene.index,seed=scene.seed,case=scene.case,valid=valid,
                clear=clear,tracking=tracking,grade=initial['quality'],ready=tracking and clear,
                reason=grid.reason,angle_deg=angle,median_height_l=height,click_error_px=offset,
                hit=int((support&desk).sum()),union=int((support|desk).sum()))


def summary(rows):
    result = dict(scenes=len(rows),reason=dict(Counter(r['reason'] for r in rows if r['reason'])),
                  visible_iou=sum(r['hit'] for r in rows)/sum(r['union'] for r in rows))
    for key in ('valid','clear','tracking','ready'):
        result[key] = sum(r[key] for r in rows)
        result[key+'_rate'] = result[key]/len(rows)
    for key in ('angle_deg','median_height_l'):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = dict(n=len(values),median=float(np.median(values)) if values else None,
                           p95=float(np.percentile(values,95)) if values else None)
    return result


def main():
    started = perf_counter()
    model = localization.Localizer()
    predictor = geometry.Geometry()
    rows = []
    try:
        with Studio() as studio, ThreadPoolExecutor(max_workers=1) as worker:
            for index in (j+32*k for j in range(32) for k in range(8)):
                with Scene(index,studio=studio) as scene:
                    row = evaluate(scene,model,worker,predictor)
                rows.append(row)
                if index in (0,32):
                    print(row,flush=True)
                if len(rows)%32 == 0:
                    print(len(rows),round(perf_counter()-started,1),'s',flush=True)
    finally:
        predictor.close()
    if len(rows)!=COUNT or len({r['index'] for r in rows})!=COUNT:
        raise AssertionError('Incomplete first-frame cohort')
    report = dict(protocol='One RGB image per scene, unmodified M6-D reset, no latency or viewpoint shift.',
                  valid='Fitted plane accepted by SpatialMap. Does not imply accuracy.',
                  clear='Valid plane and local footprint clearance at origin.',
                  ready='Clear and M6-D grade good or fair. Real asynchronous freshness not tested.',
                  error='Valid scenes only. Per-scene median absolute desk height in estimated L on stride-4 samples.',
                  elapsed_s=perf_counter()-started,all=summary(rows),
                  groups={case:summary([r for r in rows if r['case']==case]) for case in CASES},
                  clips=sorted(rows,key=lambda r:r['index']))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(OUT,report['all'])


if __name__=='__main__':
    main()
