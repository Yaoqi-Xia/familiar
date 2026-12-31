"""007-P. Emit compact RGB frames once and reuse across all trajectory branches.

Run as a module without options for the pilot. Pass --full to resume up to
the full split sizes. H is the RGB tracker projection. H_true, bounds and
props are evaluation metadata and never used to crop the model input.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .scene_o import Studio
from .scene_p import LIMIT, SceneP, samples


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/world_p/data'
PILOT = {'train':128,'val':32,'test':64}
BUDGET = 2_000_000_000


def record(scene,tracker):
    rgbs,charts,truth = [],[],[]
    for key in range(int(scene.frame_index.max())+1):
        image,h = scene.observation(key)
        if not key:
            tracker.reset(image,scene.click.tolist(),0.)
        else:
            now = float(np.flatnonzero(scene.frame_index==key)[0])/5.
            tracker.observe(image,now)
            tracker.locate(np.zeros(2))
        rgbs.append(image)
        charts.append(tracker.matrix())
        truth.append(h)
    packed = dict(rgb=np.stack(rgbs),H=np.asarray(charts,'f'),H_true=np.asarray(truth,'f'),
                  frame=scene.frame_index,seed=scene.seed,case=scene.case,bounds=scene.bounds,
                  props=np.array([[p.x,p.y,p.rx,p.ry,p.height,p.round] for p in scene.props],float).reshape(-1,6))
    if not np.isfinite(packed['H']).all():
        raise ValueError('invalid M6-D calibration')
    packed.update(samples(scene))
    return packed


def main():
    from runtime.localization import Localizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--split',choices=tuple(LIMIT),nargs='+',default=['train','val','test'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    counts = LIMIT if args.full else PILOT
    tracker = Localizer()
    size = sum(p.stat().st_size for p in OUT.glob('*/*.npz'))
    with Studio() as studio:
        for split in args.split:
            path = OUT/split
            path.mkdir(exist_ok=True,parents=True)
            events = np.zeros(2)
            for i in range(counts[split]):
                file = path/f'{i:04d}.npz'
                if file.exists():
                    with np.load(file) as data:
                        events += data['outcome'][:,:,3:].sum((0,1))
                    continue
                with SceneP(split,i,studio) as scene:
                    packed = record(scene,tracker)
                if size+packed['rgb'].nbytes+100000>BUDGET:
                    raise RuntimeError('generation capped at 2 GB')
                tmp = file.with_suffix('.npz.part')
                with tmp.open('wb') as handle:
                    np.savez(handle,**packed)
                tmp.replace(file)
                size += file.stat().st_size
                events += packed['outcome'][:,:,3:].sum((0,1))
                if not i or (i+1)%32==0:
                    print(split,i+1,'MB',round(size/1e6,1),'events %',np.round(100*events/((i+1)*192),1),flush=True)


if __name__=='__main__':
    main()
