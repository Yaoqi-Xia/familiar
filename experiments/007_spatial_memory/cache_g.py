"""Extract frozen RGB observations once per camera path for the paired 007-G trials."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from .vision_g import DATA, OUT, PROTOCOL, SIZES, Vision, prepare, sources
else:
    from vision_g import DATA, OUT, PROTOCOL, SIZES, Vision, prepare, sources


def schedule(splits):
    for split in splits:
        block = 1 if split == "long" else 4
        for i in range(0, SIZES[split], block):
            yield split, range(i, i + block)


def folder(out, split):
    return out / "cache" / split


def row(folder, idx):
    return folder / f"group_{idx:04d}.npz"


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in ("rgb", "xy", "actions", "seed", "camera", "surface", "kind", "special")}


def check_lock(out):
    spec = json.loads((out / "locked.json").read_text())
    if spec["sources"] != sources() or spec["protocol"] != PROTOCOL:
        raise RuntimeError("Frozen source or protocol mismatch")
    return spec


@torch.inference_mode()
def cache(data, out, splits, wait):
    prepare()
    if set(splits) & {"test", "long"}:
        check_lock(out)
    vision = Vision()
    meta = dict(sources=vision.hashes, protocol=PROTOCOL)
    out.mkdir(exist_ok=True, parents=True)
    marker = out / "inputs.json"
    if marker.exists() and json.loads(marker.read_text()) != meta:
        raise RuntimeError("Use a fresh cache")
    marker.write_text(json.dumps(meta, indent=2))
    for name in splits:
        folder(out, name).mkdir(exist_ok=True, parents=True)
    pending = list(schedule(splits))
    done = 0
    start = last = time.perf_counter()
    while pending:
        for item in pending:
            split, indices = item
            dest = folder(out, split)
            if all(row(dest, idx).exists() for idx in indices):
                pending.remove(item)
                break
            if not all(row(data/split, idx).exists() for idx in indices):
                continue
            batch = [load(row(data/split, idx)) for idx in indices]
            rgb = np.stack([x.pop("rgb") for x in batch])
            click = np.stack([x["xy"][0, 0] for x in batch])
            result = vision.clips(rgb, click, multi=split != "train")
            del rgb
            for j, idx in enumerate(indices):
                path = row(dest, idx)
                if path.exists():
                    continue
                record = {k: v[j] for k, v in result.items()}
                if not all(np.isfinite(v).all() for v in record.values()):
                    raise ValueError(path)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, **batch[j], **record, protocol=PROTOCOL)
                tmp.rename(path)
            pending.remove(item)
            done += len(indices)
            last = time.perf_counter()
            if done <= 16 or done % 32 == 0 or indices.stop == SIZES[split]:
                print("Cache", split, indices.stop, "processed", done, "seconds", round(last-start, 1))
            break
        else:
            if time.perf_counter() - last > wait:
                raise TimeoutError(f"Waiting for {pending[0]}")
            time.sleep(2)
    print("Frozen features ready", splits, round(time.perf_counter()-start, 1), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--splits", nargs="+", choices=SIZES, default=["train", "val"])
    parser.add_argument("--wait", type=int, default=600)
    args = parser.parse_args()
    cache(args.data, args.out, args.splits, args.wait)
