"""007-Q. Reuse the immutable 007-P source corpus. Never cache full MoGe maps."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from runtime.fusion_q import ACTIVE, SHAPE, pack
from runtime.geometry import Geometry


RUNS = Path(__file__).resolve().parents[2] / 'runs/007_spatial_memory'
SOURCE = RUNS / 'world_p/data'
OUT = RUNS / 'world_q/features'
CAP = 900 * 2**20
COUNTS = {'train':(128,1024), 'val':(32,128), 'test':(64,256)}


def process(engine, pool, path, dest, remaining):
    with np.load(path, allow_pickle=False) as data:
        chart = data['H']
        if not dest.exists():
            if len(chart)*np.prod(SHAPE)*2+256 > remaining:
                raise RuntimeError('007-Q features capped at 900 MiB')
            rgb = data['rgb']
            if rgb.shape != (len(chart),360,640,3):
                raise ValueError(f'Invalid shape at {path}')
            jobs = [pool.submit(pack,im,engine.infer(im),h) for im,h in zip(rgb,chart)]
            frames = np.stack([job.result() for job in jobs])
            tmp = dest.with_suffix('.npy.part')
            with tmp.open('wb') as stream:
                np.save(stream,frames,allow_pickle=False)
            tmp.replace(dest)
        else:
            frames = np.load(dest,allow_pickle=False)
    if frames.shape != (len(chart),*SHAPE) or frames.dtype!=np.float16 or not np.isfinite(frames).all():
        raise ValueError(f'Invalid features at {dest}')
    return frames[:,ACTIVE,:,9].mean((1,2),dtype=np.float64).tolist()


def main():
    cv2.setNumThreads(1)
    start = perf_counter()
    used = sum(p.stat().st_size for p in OUT.glob('*/*.npy'))
    valid = {s:[] for s in COUNTS}
    engine = Geometry()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for stage in ('pilot','full'):
                for split,(small,full) in COUNTS.items():
                    folder = OUT/split
                    folder.mkdir(parents=True,exist_ok=True)
                    for i in range(small) if stage=='pilot' else range(small,full):
                        path = SOURCE/split/f'{i:04d}.npz'
                        dest = folder/f'{i:04d}.npy'
                        new = not dest.exists()
                        valid[split].extend(process(engine,pool,path,dest,CAP-used))
                        if new:
                            used += dest.stat().st_size
                        if i==0 or (i+1)%64==0 or i+1==small:
                            print(stage,split,i+1,'frames',len(valid[split]),'missing',
                                  valid[split].count(0.),'valid',round(np.mean(valid[split]),4),
                                  's',round(perf_counter()-start,1),'MB',round(used/1e6,1),flush=True)
                report = {s:dict(frames=len(v),failed=v.count(0.),mean_valid=np.mean(v)) for s,v in valid.items()}
                report.update(bytes=used,seconds=perf_counter()-start,peak_mib=engine.peak)
                (OUT/f'{stage}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
                print(stage,'complete',report,flush=True)
    finally:
        engine.close()


if __name__=='__main__':
    main()
