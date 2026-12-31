"""Train 007-C on 512 simulated scenes. Freeze a validation-selected checkpoint before testing."""

import argparse
import csv
from datetime import datetime
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
FIELDS = "epoch stage clips updates lr loss train_mean_px224 val_mean_px224 val_p95_px224 val_acc val_score seconds".split()


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False, default=str), encoding="utf-8")


def validation_score(measures):
    return measures["mean_px224"] + 40 * (1 - measures["visibility_accuracy"])


def finalize(out, data, model, objective, used_seeds, best_epoch, timeout):
    """Do not open any test clip until best_epoch has been selected."""
    from curriculum import Clips
    from metrics import formal_score
    from trainer_c import infer

    test = Clips(data / "test")
    test.load(64, timeout)
    if used_seeds.intersection(test.seeds):
        raise ValueError("Repeated scene seed in test set")
    save(out / "test_manifest.json", test.summary())
    started = perf_counter()
    points, states = infer(model, objective, test, streaming=True)
    elapsed = perf_counter() - started
    np.savez(out / "test_predictions.npz", xy=points, vis=states)
    report = {"selected_epoch": best_epoch, "stream_batch8_seconds": elapsed}
    for name, indices in [("all", slice(None)), ("standard", slice(48)), ("new_material", slice(48, 64))]:
        part = formal_score(test.xy[indices], test.vis[indices], points[indices], states[indices])
        report[name] = part
        print(name, "mean and p95 px224", part["mean_px224"], part["p95_px224"],
              "accuracy", part["visibility_accuracy"], "coverage", part["visible_coverage"], flush=True)
    report["by_motion"] = {}
    for kind in sorted(set(test.kinds)):
        indices = np.array(test.kinds) == kind
        part = formal_score(test.xy[indices], test.vis[indices], points[indices], states[indices])
        part["clips"] = np.flatnonzero(indices).tolist()
        report["by_motion"][kind] = part
    save(out / "test.json", report)


def train(args, out):
    import torch
    from curriculum import Clips, STAGES, order
    from metrics import score
    from network import Tracker
    from objective import Objective
    from trainer_c import TrainGraph, infer

    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("007-C needs a CUDA GPU with BF16")
    model = Tracker().cuda()
    # Set before training. This keeps the hidden-class costs fixed across the curriculum.
    objective = Objective(torch.tensor([1., 6., 6.])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.05)
    training, validation = Clips(args.data / "train"), Clips(args.data / "val")
    save(out / "protocol.json", dict(seed=args.seed, data=args.data.resolve(), precision="BF16",
         parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(),
         torch=torch.__version__, micro=args.micro, epochs=12, updates_per_epoch=64,
         validation_rule="min mean_px224 + 40 * (1 - visibility_accuracy), earliest tie",
         train_selections_per_epoch=512, visibility_weights=[1, 6, 6]))
    start_epoch = 1
    history = []
    if args.resume:
        checkpoint = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        start_epoch = len(history) + 1
        del checkpoint
    graph = None
    started = perf_counter()
    for epoch in range(start_epoch, 13):
        start = perf_counter()
        stage = (epoch-1) // 3
        training.load((128, 256, 512, 512)[stage], args.wait)
        indices = order(epoch, training.kinds, args.seed)
        if graph is None or epoch == 7:
            del graph
            gc.collect()
            torch.cuda.empty_cache()
            batch = training.batch(indices[:args.micro])
            graph = TrainGraph(model, objective, optimizer, batch, 16 if epoch <= 6 else 32)
        lr, loss, train_error = graph.epoch(training, indices, epoch, args.seed, stage)
        if not validation.kinds:
            validation.load(64, args.wait)
        if training.seeds.intersection(validation.seeds):
            raise ValueError("Repeated seed between train and validation sets")
        xy, vis = infer(model, objective, validation)
        report = score(validation.xy, validation.vis, xy, vis)
        value = validation_score(report)
        save(out / f"val_{epoch:02d}.json", report)
        record = dict(zip(FIELDS, [epoch, STAGES[stage], len(set(indices)), epoch * 64, lr,
                                 loss, train_error, report["mean_px224"], report["p95_px224"],
                                 report["visibility_accuracy"], value, perf_counter()-start]))
        print("Validation", json.dumps(record), flush=True)
        history.append(record)
        torch.save(model.state_dict(), out / f"epoch_{epoch:02d}.pt")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history),
                   out / "resume.tmp")
        (out / "resume.tmp").replace(out / "latest.pt")
        with (out / "history.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(history)

    if not training.kinds:
        training.load(512)
        validation.load(64)
    save(out / "training_manifest.json", {"train": training.summary(), "val": validation.summary()})
    selected = min(history, key=lambda row: row["val_score"])
    best = selected["epoch"]
    save(out / "selection.json", dict(selected=selected,
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
              elapsed_this_session=perf_counter()-started, start_epoch=start_epoch))
    print(f"Locked epoch {best} before opening test data.", flush=True)
    del graph, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    model.load_state_dict(torch.load(out / f"epoch_{best:02d}.pt", map_location="cuda", weights_only=True))
    finalize(out, args.data, model, objective, training.seeds | validation.seeds, best, args.wait)


def render(out, data):
    from preview_c import save_curves, save_test
    with np.load(out / "test_predictions.npz") as results:
        save_curves(out)
        save_test(data / "test", out, results["xy"], results["vis"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["C"], nargs="?", help="007-C via the project launcher")
    parser.add_argument("--data", type=Path, default=ROOT / "data_c")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--micro", type=int, choices=(1, 2), default=2)
    parser.add_argument("--wait", type=int, default=0, help="wait for an active renderer, seconds per stage")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true", help="generate the simulation splits only")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--render", type=Path, help="rebuild plots from a completed run only")
    mode.add_argument("--timing", type=Path, help="time a frozen run on single validation streams")
    args = parser.parse_args()
    if args.generate:
        # On hybrid laptops importing CUDA first can change the OpenGL device.
        from scene import generate_full
        return generate_full(args.data)
    if args.render or args.timing:
        out = args.render or args.timing
        protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
        data = Path(protocol["data"])
        if args.render:
            return render(out, data)
        from benchmark_c import benchmark
        return benchmark(out, data)
    out = args.resume or ROOT / datetime.now().strftime("formal_%Y%m%d_%H%M%S_%f")
    print("007-C results:", out, flush=True)
    if args.resume:
        if (out / "test_predictions.npz").exists():
            parser.error("This run already evaluated the test set. Use --render to rebuild plots.")
        protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
        args.seed, args.micro, args.data = protocol["seed"], protocol["micro"], Path(protocol["data"])
    else:
        out.mkdir(parents=True)
    train(args, out)
    render(out, args.data)


if __name__ == "__main__":
    main()
