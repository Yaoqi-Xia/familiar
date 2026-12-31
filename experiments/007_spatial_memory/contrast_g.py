"""Two-frame and wrong-image controls on the same post-lock G3 observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import cache_g, joint_g
    from .vision_g import Vision, DATA, OUT, SIZES, prepare
else:
    import cache_g, joint_g
    from vision_g import Vision, DATA, OUT, SIZES, prepare


def error(x, y):
    return np.linalg.norm(x-y, axis=-1)


def paired(diff):
    rows = diff.mean(1)
    indices = np.random.default_rng(73008).integers(len(rows), size=(10000, len(rows)))
    return dict(mean=float(rows.mean()), ci95=np.percentile(rows[indices].mean(1), [2.5,97.5]).tolist())


@torch.inference_mode()
def frames(data, out, start, size, vision, model):
    ticks = np.arange(12,97,12)
    ids = range(start,start+size)
    loaded = []
    for i in ids:
        with np.load(cache_g.row(cache_g.folder(out,"test"),i)) as f:
            loaded.append(dict(f))
    cache = {k:np.stack([x[k] for x in loaded]) for k in loaded[0]}
    video = []
    for i in ids:
        with np.load(cache_g.row(data/"test",i)) as f:
            video.append(f["rgb"][np.r_[0,ticks]])
    video = np.stack(video)
    initial = video[:, 0]
    click = cache["xy"][:, 0, 0]
    # Both controls retain the original actions and F2 motion slots.
    feat = vision.tensor(cache["F2"])
    slots = vision.tensor(cache["slots"])
    cmd = vision.tensor(cache["actions"])
    q, _ = model.integrate(cmd,slots)
    q = q[:,ticks-1]
    origin = feat[:, :1]
    pred = model(feat,slots,cmd)[0][:,ticks-1]
    points = dict(full=pred, full_anchor=feat[:,ticks,:2])
    for key, current in (("two_frame",video[:,1:]),("wrong_rgb",np.roll(video[:,1:],1,0))):
        sequences = np.stack([np.repeat(initial,len(ticks),axis=0),current.reshape(-1,360,640,3)],1)
        views = vision.clips(sequences,np.repeat(click,len(ticks),axis=0))
        now = vision.tensor(views["F2"][:,1]).reshape(len(ids),len(ticks),-1)
        # Only the initial and selected observation are available to both visual branches.
        points[key] = model.project(origin, now, .5*(origin[...,10:]+now[...,10:]), q)[0]
        points[key + "_anchor"] = now[..., :2]
    result = {k:v.cpu().numpy() for k,v in points.items()}
    result.update(truth=cache["xy"][:,3][:,ticks],anchor=cache["xy"][:,1][:,ticks],camera=cache["camera"])
    return result


def main(data, out):
    cache_g.check_lock(out)
    prepare()
    vision = Vision("cuda", ("F2",))
    model = joint_g.restore("G3", vision.bodies["F2"], out, "cuda")
    parts = []
    for i in range(0, SIZES["test"], 4):
        parts.append(frames(data, out, i, 4, vision, model))
        if i%32 == 28:
            print("Visual controls", i+4)
    arch = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(out/"two_views.npz", **arch)
    final = {}
    for name in ("full","two_frame","wrong_rgb"):
        err = error(arch[name], arch["truth"])
        anch = error(arch[name+"_anchor"],arch["anchor"])
        d = err - error(arch["full"],arch["truth"])
        final[name] = dict(mean=float(err.mean()), anchor=float(anch.mean()), versus_full=paired(d),
                           by_camera={str(k):float(err[arch["camera"]==k].mean()) for k in np.unique(arch["camera"])})
    print(final)
    (out/"two_views.json").write_text(json.dumps(final,indent=2,allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--out",type=Path,default=OUT)
    args = p.parse_args()
    main(args.data,args.out)
