"""Locked 007-J inference. Render in bounded blocks, then replay the entire temporal state."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
import torch

if __package__:
    from . import body_f, cache_j, data_h, infer_h, model_j as j, prepare_j, runtime_h, runtime_j, tracks_h
else:
    import body_f, cache_j, data_h, infer_h, model_j as j, prepare_j, runtime_h, runtime_j, tracks_h


HELD_OUT = ("test", "unseen", "long", "reg", "reglong", "fresh")
INPUT = {"A": "A", "B": "B", "C": "C", "D": "C", "G": "C"}
FRAME = (360, 640, 3)


def locks(models, arms, smoke):
    """Check every requested lock and file before reading trajectories."""
    records = {}
    for arm in arms:
        folder = models / arm
        spec = json.loads((folder/"lock.json").read_text(encoding="utf-8"))
        if spec["arm"] != arm or spec["pilot"] != smoke or spec["sha256"] != body_f.digest(folder/"best.pt"):
            raise ValueError(f"Not a matching locked checkpoint for {arm} in {folder}")
        records[arm] = spec
    if not arms or len(set(arms)) != len(arms) or len({r["seed"] for r in records.values()}) != 1:
        raise ValueError("Select unique arms from a common seed")
    return records


def blocks(path, steps, chunk):
    """Stream the RGB member of the original NPY v1 archives without allocating a long movie."""
    count = int(np.prod(FRAME))
    with zipfile.ZipFile(path) as archive, archive.open("rgb.npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(f"Unexpected RGB archive version in {path}")
        shape, transposed, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (steps+1, *FRAME) or transposed or dtype != np.uint8:
            raise ValueError(f"Unexpected RGB array in {path}")
        first = np.frombuffer(f.read(count), np.uint8).reshape(FRAME)
        for start in range(0, steps, chunk):
            n = min(steps-start, chunk)
            raw = np.frombuffer(f.read(n*count), np.uint8).reshape(n, *FRAME)
            yield slice(start, start+n), first, raw
        if f.read(1):
            raise ValueError("Unexpected trailing RGB bytes")


def request(source, case):
    """A clean camera image is independent of the body command in G's paired controls."""
    if source == "A":
        return source, "A" if case in "AC" else "D"
    return source, case


def repeated(source, case):
    return case == "A" or (source == "A" and case == "C")


def render(cut, first, raw, plans, requests):
    images = {}
    for source, case in requests:
        foot, diameter = plans[case]
        if repeated(source, case):
            if cut.start:
                continue
            rgb, bounds = first[None], slice(0, 1)
        else:
            rgb = np.broadcast_to(first, raw.shape) if case == "C" else raw
            bounds = cut
        images[source, case] = cache_j.resized(rgb, foot[bounds], diameter[bounds], source)
    return cut, images


def observations(path, plans, front, branches, device, chunk, pool):
    """Share imagery and frozen visual prefixes across C, D and global-read G."""
    n = len(plans["D"][0])
    requests = sorted({request(INPUT[arm], case) for arm in branches for case in plans})
    features = {(a, k): [] for a in branches for k in plans}
    tasks = ((*parts, plans, requests) for parts in blocks(path, n, chunk))
    for cut, batch in cache_j.ordered(pool, render, tasks, limit=2):
        for (source, case), images in batch.items():
            prefix = front(torch.as_tensor(images, device=device)).half().float()
            grid = None
            if source == "C" and any(a in branches for a in ("D", "G")):
                bounds = slice(0, 1) if case == "A" else cut
                b, d = plans[case]
                grid = torch.as_tensor(j.roi(b[bounds], d[bounds]), device=device)
            for arm, (tail, _) in branches.items():
                if INPUT[arm] != source:
                    continue
                f = tail(prefix, grid if arm in ("D", "G") else None, arm == "G")
                features[arm, case].append(f)
    result = {}
    for arm in branches:
        for case in plans:
            _, key = request(INPUT[arm], case)
            f = torch.cat(features[arm, key])
            if repeated(INPUT[arm], case):
                f = f.expand(n, -1)
            result[arm, case] = f[None]
    return result


def outputs(pred, cue, feet, diam):
    xy, conf = pred[0][0].cpu().numpy(), pred[1][0].sigmoid().cpu().numpy()
    if not np.isfinite(xy).all() or not np.isfinite(conf).all():
        raise ValueError("Non-finite prediction")
    return dict(xy=xy, conf=conf, valid=j.valid(xy, conf, cue), foot=feet, diameter=diam)


def episode(split, i, baseline, front, branches, device, chunk, pool):
    obs = prepare_j.sample(split, i)
    cases = "DABC" if split in ("reg", "reglong") else "D"
    inputs, plans = {}, {}
    for case in cases:
        data = data_h.stack([infer_h.static(obs, case)], device)
        inputs[case] = data
        feet, d = j.plan(baseline, data)
        plans[case] = feet[0], d[0]
    reads = observations(prepare_j.source(split, i), plans, front, branches, device, chunk, pool)
    feet, sizes = plans["D"]
    records = {}
    if split not in ("test", "unseen", "long", "reg", "reglong"):
        records["H3"] = outputs(baseline(inputs["D"], "H3"), obs["cue"], feet, np.zeros_like(sizes))
    for arm, (_, motion) in branches.items():
        diameter = np.zeros_like(sizes) if arm == "A" else np.full_like(sizes, 24.) if arm == "B" else sizes
        records[arm] = outputs(motion(inputs["D"], reads[arm, "D"]), obs["cue"], feet, diameter)
        for case in cases[1:]:
            control = motion(inputs[case], reads[arm, case])[0]
            records[arm]["xy_"+case] = control[0].cpu().numpy()
    return records


@torch.inference_mode()
def run(models, eval_dir, arms, splits, smoke=False, limit=None, block=96, device="cuda"):
    if not 1 <= block <= 96:
        raise ValueError("Use blocks of 1 to 96 frames")
    if (smoke or limit is not None) and set(splits).intersection(HELD_OUT):
        raise ValueError("Smoke tests and partial runs can use only pilot or validation")
    if limit is not None and limit < 1:
        raise ValueError("Expected a positive clip count")
    records = locks(models, arms, smoke)
    cv2.setNumThreads(1)
    baseline = runtime_h.restore(tracks_h.OUT, "H3", device)
    front, branches = None, {}
    for arm in arms:
        prefix, tail, motion = runtime_j.networks(arm, device, folder=models/arm)
        for key in ("scene", "calibrate"):
            original = getattr(baseline.space, key).state_dict()
            actual = getattr(motion.h.space, key).state_dict()
            torch.testing.assert_close(actual, original, atol=0., rtol=0.)
        if front is None:
            front = prefix
        else:
            torch.testing.assert_close(front.state_dict(), prefix.state_dict(), atol=0., rtol=0.)
        branches[arm] = tail, motion
        del prefix
    with ThreadPoolExecutor(2) as pool:
        for split in splits:
            start = time.perf_counter()
            count = min(j.SIZES[split], limit or j.SIZES[split])
            for i in range(count):
                paths = {a: tracks_h.path(eval_dir/a/split, i) for a in arms}
                if split in ("val", "pilot", "fresh"):
                    paths["H3"] = tracks_h.path(eval_dir/"H3"/split, i)
                digests = {arm: rec["sha256"] for arm, rec in records.items()}
                digests["H3"] = "locked_H3_70801"
                todo = {}
                for arm, path in paths.items():
                    if path.is_file():
                        with np.load(path) as saved:
                            if str(saved["sha256"]) != digests[arm] or int(saved["block"]) != block:
                                raise ValueError(f"Stale evaluation record in {path}. Use a separate output folder.")
                    elif arm != "H3":
                        todo[arm] = branches[arm]
                if not todo and all(file.is_file() for file in paths.values()):
                    continue
                result = episode(split, i, baseline, front, todo or branches, device, block, pool)
                for arm, data in result.items():
                    if not paths[arm].exists():
                        tracks_h.save(paths[arm], **data, sha256=digests[arm], block=block)
                if not i or (i+1) % 8 == 0 or i+1 == count:
                    print(split, i+1, "/".join(arms), round(time.perf_counter()-start, 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    p.add_argument("--eval-dir", type=Path)
    p.add_argument("--arms", nargs="+", choices=INPUT, default=["C", "D", "A", "B"])
    p.add_argument("--splits", nargs="+", choices=(*HELD_OUT, "pilot", "val"))
    p.add_argument("--block", type=int, default=96)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a.models or j.OUT/("smoke" if a.smoke else "models"),
        a.eval_dir or j.OUT/("eval_smoke" if a.smoke else "eval"), a.arms,
        a.splits or (("pilot",) if a.smoke else HELD_OUT), a.smoke, a.limit, a.block, a.device)


if __name__ == "__main__":
    main()
