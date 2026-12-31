"""007-C2 training. Only the 007-C training and validation splits and extra C2 training scenes are used."""

import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from curriculum import Clips, order
from formal import FIELDS, ROOT, validation_score, save
from metrics import formal_score
from network import Tracker
from objective import Objective
from schedule_c2 import mixed_plan, balanced_plan
from trainer_c import TrainGraph, infer


SEED = 71
OLD = ROOT / "data_c"
NEW = ROOT / "data_c2"
BASELINE = ROOT / "formal_20261226_123328_610495"


def prepare(arm, out):
    training = Clips(OLD / "train", capacity=2048 if arm == "C" else 512)
    training.load(512)
    validation = Clips(OLD / "val")
    validation.load(64)
    old_manifest = json.loads((BASELINE / "training_manifest.json").read_text(encoding="utf-8"))
    if {"train": training.summary(), "val": validation.summary()} != old_manifest:
        raise RuntimeError("Original training or validation split changed")
    if arm == "C":
        training.load(2048, timeout=1200, extra_folder=NEW / "train", held_out=False)
        plan = balanced_plan(training.kinds, SEED)
    else:
        original = np.stack([order(e, training.kinds, SEED) for e in range(1, 13)])
        plan = mixed_plan(training.kinds, original, SEED, 1 if arm == "A" else 4)
    if training.seeds & validation.seeds:
        raise RuntimeError("Training and validation seeds overlap")
    if (out / "plan.npy").exists():
        np.testing.assert_array_equal(np.load(out / "plan.npy"), plan)
    else:
        np.save(out / "plan.npy", plan)
    save(out / "training_manifest.json", {"train": training.summary(), "val": validation.summary(),
         "draws_by_kind": [dict(Counter(np.asarray(training.kinds)[row].tolist())) for row in plan],
         "sampled_labels": np.bincount(training.vis[plan].ravel(), minlength=3).tolist()})
    return training, validation, plan


def atomic_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(arm, out, resume, *, model_factory=Tracker, match=None):
    if out.exists() and (out / "selection.json").is_file():
        if resume:
            print("Already locked", out, flush=True)
            return
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=resume)
    print("Preparing", arm, out, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    torch.manual_seed(SEED)
    model = model_factory().cuda()
    initial = hashlib.sha256()
    for v in model.state_dict().values():
        initial.update(v.detach().cpu().numpy().tobytes())
    objective = Objective(torch.tensor([1., 6., 6.])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.05)
    training, validation, plan = prepare(arm, out)
    epochs, floor = len(plan), 0. if arm == "A" else 1e-5
    protocol = dict(arm=arm, seed=SEED, initial_sha256=initial.hexdigest(),
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    precision="BF16", micro=2, batch=8, epochs=epochs, updates_per_epoch=64,
                    parameters=sum(p.numel() for p in model.parameters()), data=str(OLD),
                    extra_train=str(NEW / "train") if arm == "C" else None,
                    lr_peak=.0003, lr_floor=floor, warmup_updates=round(.05 * 64 * epochs),
                    validation_rule="min mean_px224 + 40 * (1 - visibility_accuracy), earliest tie",
                    visibility_weights=[1, 6, 6], blur_and_truncation_change_epoch=7)
    if match is not None:
        # Reject mismatched data, initialization and optimizer settings before the first step.
        reference = json.loads((match / "protocol.json").read_text(encoding="utf-8"))
        if protocol != reference:
            raise ValueError("Control run protocol differs from the reference")
        np.testing.assert_array_equal(plan, np.load(match / "plan.npy"))
        if (out / "training_manifest.json").read_bytes() != (match / "training_manifest.json").read_bytes():
            raise ValueError("Control data manifest differs from the reference")
        protocol.update(model=model_factory.__name__, matched_to=str(match.resolve()))
    if (out / "protocol.json").exists():
        if json.loads((out / "protocol.json").read_text(encoding="utf-8")) != protocol:
            raise ValueError("Resume protocol mismatch")
    save(out / "protocol.json", protocol)
    history = []
    latest = out / "latest.pt"
    if resume and latest.is_file():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        del checkpoint
    start_epoch = len(history) + 1
    graph = None
    for epoch in range(start_epoch, epochs + 1):
        start = perf_counter()
        ids = plan[epoch - 1]
        if graph is None or epoch == 7:
            del graph
            gc.collect()
            torch.cuda.empty_cache()
            graph = TrainGraph(model, objective, optimizer, training.batch(ids[:2]), 16 if epoch <= 6 else 32)
        lr, loss, error = graph.epoch(training, ids, epoch, SEED, min(3, (epoch - 1)//3),
                                      epochs=epochs, floor=floor, verbose=False)
        xy, vis = infer(model, objective, validation)
        report = formal_score(validation.xy, validation.vis, xy, vis)
        value = validation_score(report)
        save(out / f"val_{epoch:02d}.json", report)
        np.savez(out / f"val_{epoch:02d}.npz", xy=xy, vis=vis)
        record = dict(zip(FIELDS, [epoch, arm, len(set(ids)), epoch * 64, lr, loss, error,
                                   report["mean_px224"], report["p95_px224"],
                                   report["visibility_accuracy"], value, perf_counter()-start]))
        history.append(record)
        atomic_checkpoint(out / f"epoch_{epoch:02d}.pt", model.state_dict())
        atomic_checkpoint(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history))
        with (out / "history.tmp").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(history)
        (out / "history.tmp").replace(out / "history.csv")
        recalls = " ".join(f"{x:.1%}" for x in report["recall"].values())
        print(f"{arm} {epoch:02d}/{epochs}  train {error/.35:.2f}  val {report['mean_px640']:.2f} "
              f"p95 {report['p95_px640']:.2f} px640  recall {recalls}  {record['seconds']:.1f}s", flush=True)

    selected = min(history, key=lambda row: row["val_score"])
    save(out / "selection.tmp", dict(selected=selected, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, elapsed_this_session=perf_counter()-started,
         start_epoch=start_epoch, epoch_seconds=sum(row["seconds"] for row in history)))
    (out / "selection.tmp").replace(out / "selection.json")
    print(arm, "locked epoch", selected["epoch"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", choices=("A", "B", "C", "AB", "BC", "ABC"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("007-C2 requires CUDA BF16")
    for arm in args.arms:
        train(arm, args.out / arm, args.resume)
        gc.collect()


if __name__ == "__main__":
    main()
