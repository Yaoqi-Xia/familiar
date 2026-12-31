"""Supervision only. Ray-cast the source endpoint of each 007-H optical flow track.

The RGB tracker supplies source coordinates at time t, before the action takes
effect. Neither scene geometry nor these annotation files enter the tracker.
"""
import argparse
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_h, tracks_h
else:
    import scene_h, tracks_h

SPLITS = ("pilot","train","trainlong","val")
FOLDER = "plane_exact"


def labels(model, data, template, seed, pixels, eye, axes, focal, mocap):
    scene_h.layout(model,data,template,seed)
    desk = model.geom("desk").id
    steps, count, _ = pixels.shape
    if count != 32 or eye.shape != (steps+1,3) or axes.shape != (steps+1,3,3):
        raise ValueError(f"Invalid label shapes at {seed}")
    local = np.full((steps,count,3), -1., dtype=np.float64)
    local[..., :2] = (pixels - [319.5, 179.5]) / [focal, -focal]
    directions = np.ascontiguousarray(local @ axes[:-1].transpose(0,2,1))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    hits = np.empty((steps,count), dtype=np.int32)
    depth = np.empty((steps,count), dtype=np.float64)
    for t in range(steps):
        if t == 0 or not np.array_equal(mocap[t],mocap[t-1]):
            data.mocap_pos[0] = mocap[t]
            mj.mj_fwdPosition(model,data)
        # The desk props can move relative to the compiled model. Scalar rays
        # avoid multiRay's angular culling based on the template bounds.
        ids = hits[t]
        origin = eye[t]
        for k, ray in enumerate(directions[t]):
            depth[t,k] = mj.mj_ray(model,data,origin,ray,None,True,-1,ids[k:k+1])
    # Ignore the desk's vertical sides and all objects above its surface.
    height = eye[:-1,None,2]+depth*directions[...,2]
    return (hits==desk) & (np.abs(height)<1.e-6)


def process(renderer, file, split, i, out):
    with np.load(file) as f:
        pixels = f["tracks"][..., :2]
    with np.load(tracks_h.source(split,i)) as f:
        seed = int(f["seed"])
        if seed != scene_h.SEEDS[split]+i:
            raise ValueError(f"Seed mismatch at {file}")
        desk = labels(*renderer,seed,pixels,f["eye"],f["axes"],float(f["focal"]),f["mocap"])
    tracks_h.save(tracks_h.path(out/FOLDER/split,i),desk=desk,seed=seed)
    return desk.mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=tracks_h.OUT)
    p.add_argument("--splits",nargs="+",choices=SPLITS,default=SPLITS)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--wait",type=int,default=1200)
    args = p.parse_args()
    cv2.setNumThreads(1)
    renderer = scene_h.g.sim.renderer()
    pending = {(s,i) for s in args.splits for i in range(args.start,scene_h.COUNTS[s],args.stride)
               if not tracks_h.path(args.out/FOLDER/s,i).exists()}
    start = last = time.monotonic()
    seen = 0
    while pending:
        n = len(pending)
        for split in args.splits:
            for i in sorted(idx for s,idx in pending if s == split):
                file = tracks_h.path(args.out/"tracks"/split,i)
                if file.exists():
                    # Windows readers can briefly observe a sharing violation
                    # immediately after publication by the concurrent tracker.
                    for attempt in range(5):
                        try:
                            share = process(renderer,file,split,i,args.out)
                            break
                        except PermissionError:
                            if attempt == 4:
                                raise
                            time.sleep(.2 * (attempt+1))
                    pending.remove((split,i))
                    seen += 1
                    last = time.monotonic()
                    if seen == 1 or seen % 64 == 0 or not pending:
                        print(split,i,"desk",round(share,3),"remaining",len(pending),
                              "elapsed",round(last-start,1),flush=True)
        if len(pending) == n:
            if time.monotonic()-last>args.wait:
                raise TimeoutError(f"Missing tracks for {min(pending)}")
            time.sleep(1)


if __name__ == "__main__":
    main()
