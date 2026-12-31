"""007-O6. Paired M6-D / MoGe observations for repeatable camera tests."""
from pathlib import Path
import json
import numpy as np
from runtime.localization import Localizer
from runtime.geometry import Geometry
from runtime.spatial_map import SpatialMap
from .scene_o6 import COUNT, STEPS, FPS, Studio, Scene6


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o6'


def capture(scene, tracker, engine):
    records = []
    support = SpatialMap()
    for i in range(STEPS):
        data = scene.frame(i)
        t = i/FPS
        if i:
            tracker.observe(data['rgb'],t)
            tracker.locate(np.zeros(2))
        else:
            tracker.reset(data['rgb'],scene.click,t)
        live = tracker.latest
        row = dict(H=tracker.matrix().tolist(),D=live['D'],size=live['size'],
                   grade=live['quality'],confirmed=live['confirmed'],phase=data['phase'])
        if i%3==0:
            obs = engine.infer(data['rgb'])
            ok = support.update(obs.depth,obs.K,tracker.matrix(),np.zeros(2),t,obs.normal)
            row.update(K=obs.K.tolist(),ms=obs.ms,plane=support.plane[:3].tolist() if ok else None,
                       reason=support.reason)
        # Only the offline scorer reads this separate record.
        row['truth'] = {k:data[k].tolist() for k in ('K','cv','eye_l','H','normal')}
        records.append(row)
    return records


def main():
    path = OUT/'observations'
    path.mkdir(parents=True,exist_ok=True)
    tracker = Localizer()
    engine = Geometry()
    try:
        with Studio() as studio:
            for i in range(COUNT):
                with Scene6(i,studio) as scene:
                    records = capture(scene,tracker,engine)
                (path/f'{i}.json').write_text(json.dumps(records,allow_nan=False),encoding='utf8')
                print(i, 'supports', sum(r.get('plane') is not None for r in records),
                      'tracked',sum(r['grade']!='lost' for r in records),flush=True)
    finally:
        engine.close()


if __name__=='__main__':
    main()
