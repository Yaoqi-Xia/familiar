"""007-J data access, isolated H regeneration and independent follow-up scenes.

The old H and G trees stay read-only. No evaluation decisions are made here.
"""
import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

if __package__:
    from . import tracks_h
else:
    import tracks_h

OUT = tracks_h.ROOT / "composite_j"
DATA = OUT / "data"
FRESH_SEED = 898000
COUNTS = dict(tracks_h.COUNTS, fresh=128)


def source(split, i):
    if not 0 <= i < COUNTS[split]:
        raise IndexError((split, i))
    if split in ("train", "trainlong", "fresh"):
        return tracks_h.path(DATA / split, i)
    return tracks_h.source(split, i)


def sample(split, i, supervision=False):
    """Read data_h-compatible arrays without loading the full RGB stream."""
    if __package__:
        from . import data_h
    else:
        import data_h
    if supervision and split not in ("train", "trainlong", "pilot", "val"):
        raise ValueError("Only pilot, train, trainlong or val has supervision.")
    if split not in ("train", "trainlong", "fresh"):
        return data_h.sample(tracks_h.OUT, split, i, supervision=supervision)
    root = OUT if split == "fresh" else tracks_h.OUT
    with np.load(tracks_h.path(root / "visual" / split, i)) as f:
        desc, grid = f["desc"], f["grid"]
    with np.load(tracks_h.path(root / "tracks" / split, i)) as f:
        track, info, short, long, delta = (f[k] for k in ("tracks", "info", "short", "long", "delta"))
    with np.load(source(split, i)) as f:
        xy, actions = f["xy"], f["actions"]
        inputs = data_h.assemble(desc, grid, track, info, short, long, xy[0], actions)
        if supervision:
            labels = data_h.targets(f["H"], track, xy, actions)
            with np.load(tracks_h.path(root / "plane_exact" / split, i)) as support:
                labels["plane"] = support["desk"]
            labels["match"] &= labels["plane"]
            inputs.update(labels)
    return dict(inputs, delta=delta)


def generate(splits, start, stop, stride):
    # A private instance retains scene_h's generator, including the matched
    # triple schedule. Other importers keep the original immutable seed ranges.
    module = (__package__ + "." if __package__ else "") + "_j_scene"
    spec = importlib.util.spec_from_file_location(module, Path(__file__).with_name("scene_h.py"))
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    if any(max(seed, FRESH_SEED) < min(seed + generator.COUNTS[s], FRESH_SEED + COUNTS["fresh"])
           for s, seed in generator.SEEDS.items()):
        raise ValueError("The fresh H range overlaps a previous split.")
    generator.COUNTS["fresh"] = COUNTS["fresh"]
    generator.SEEDS["fresh"] = FRESH_SEED
    generator.generate(DATA, splits, start, stop, stride)


def encode_fresh(device, wait=0):
    if __package__:
        from . import encode_h
    else:
        import encode_h
    cv2.setNumThreads(1)
    encoder = encode_h.Encoder(device)
    for i in range(COUNTS["fresh"]):
        paths = [tracks_h.path(OUT / part / "fresh", i) for part in ("tracks", "visual")]
        if all(file.exists() for file in paths):
            continue
        deadline = time.monotonic() + wait
        while not source("fresh", i).is_file() and time.monotonic() < deadline:
            time.sleep(1)
        with np.load(source("fresh", i)) as f:
            rgb = f["rgb"]
        if not paths[0].exists():
            tracks_h.save(paths[0], **tracks_h.extract(rgb))
        if not paths[1].exists():
            z = np.concatenate([encoder.encode(rgb[j:j+96]) for j in range(0, len(rgb), 96)])
            tracks_h.save(paths[1], desc=z[:, :198], grid=z[:, 198:].astype("e"))
        if (i+1) % 16 == 0:
            print("Encoded fresh", i+1, flush=True)


def verify_train(split):
    """Check all regenerated arrays against the original RGB CRCs and label files."""
    archive = tracks_h.ROOT / "storage_20261228"
    with (archive / "purge_manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        crc = {row["Source"]: int(row["RgbCRC32"]) for row in csv.DictReader(f)
               if row["Source"].startswith(f"data_h/{split}/")}
    total = 0
    with zipfile.ZipFile(archive / f"data_h_{split}_labels.zip") as original:
        if len(crc) != COUNTS[split] or len(original.namelist()) != COUNTS[split]:
            raise ValueError("Unexpected training manifest size")
        for i in range(COUNTS[split]):
            file = source(split, i)
            key = f"data_h/{split}/{file.name}"
            with zipfile.ZipFile(io.BytesIO(original.read(key))) as labels:
                expected = {e.filename:e.CRC for e in labels.infolist()}
            expected["rgb.npy"] = crc[key]
            with zipfile.ZipFile(file) as regenerated:
                if {e.filename:e.CRC for e in regenerated.infolist()} != expected:
                    raise ValueError(f"Archive CRC mismatch {key}")
            total += len(expected)-1
    return dict(sequences=len(crc), rgb_crc_matches=len(crc), label_crc_matches=total)


def verify_fresh():
    """Check disjointness by seed and RGB. Only matched triples may share a stream."""
    prior = set()
    manifest = tracks_h.ROOT / "storage_20261228" / "purge_manifest.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        prior.update(int(row["RgbCRC32"]) for row in csv.DictReader(f)
                     if row["Source"].startswith(("data_h/", "data_g/")))
    for split in ("pilot", "val", "test", "long", "unseen", "reg", "reglong"):
        for i in range(COUNTS[split]):
            with zipfile.ZipFile(source(split, i)) as f:
                prior.add(f.getinfo("rgb.npy").CRC)
    streams, pairs = {}, {}
    for i in range(COUNTS["fresh"]):
        file = source("fresh", i)
        with zipfile.ZipFile(file) as f:
            crc = f.getinfo("rgb.npy").CRC
        with np.load(file) as f:
            if int(f["seed"]) != FRESH_SEED+i or f["actions"].shape != (96,2) or int(f["fps"]) != 15:
                raise ValueError(f"Unexpected fresh sequence {file}")
            xy, world, H = f["xy"], f["world"], f["H"]
            np.testing.assert_allclose(f["actions"] * .01, np.diff(world, axis=0), atol=1e-8)
            p = (H @ np.column_stack((world, np.ones(97)))[..., None])[..., 0]
            np.testing.assert_allclose(p[:,:2]/p[:,2:], xy, rtol=0., atol=.0002)
            pair = int(f["pair"])
            group = pair if pair >= 0 else i
            if crc in prior or streams.setdefault(crc, group) != group:
                raise ValueError(f"Duplicate fresh scene {file}")
            if pair >= 0:
                pairs.setdefault(pair, []).append((crc, tuple(xy[0]), tuple(xy[-1])))
    if len(pairs) != 4 or len(streams) != 120:
        raise ValueError("Unexpected number of matched scenes")
    for batch in pairs.values():
        if len(batch) != 3 or [len(set(row)) for row in zip(*batch)] != [1, 3, 1]:
            raise ValueError("Mismatched scene triple")
    return dict(first_seed=FRESH_SEED, last_seed=FRESH_SEED+COUNTS["fresh"]-1,
                sequences=COUNTS["fresh"], matched_triples=len(pairs), scenes=len(streams),
                overlap_with_h_or_g=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("generate", "encode-fresh", "verify"))
    p.add_argument("--splits", nargs="+", choices=("train", "trainlong", "fresh"),
                   default=("train", "trainlong", "fresh"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1024)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wait", type=float, default=0, help="Maximum wait for each new fresh file in seconds")
    args = p.parse_args()
    if args.operation == "generate":
        generate(args.splits, args.start, args.stop, args.stride)
    elif args.operation == "encode-fresh":
        encode_fresh(args.device, args.wait)
    else:
        for split in args.splits:
            audit = verify_fresh() if split == "fresh" else verify_train(split)
            (OUT / f"verify_{split}.json").write_text(json.dumps(audit, indent=2))
            print(split, audit)
