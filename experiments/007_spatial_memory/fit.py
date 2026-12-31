"""Memorization check on the same eight clips used for optimization."""

import csv
import json
from math import cos, pi
from time import perf_counter

import torch


def fit(model, objective, batch, output, steps, micro, graph=True, truncate=16):
    images, clicks, positions, labels = batch
    n = len(images)
    assert n == 8 and n % micro == 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.05)
    device = images.device
    buffers = tuple(x[:micro].clone() for x in batch)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # Accumulate into the same gradients before the optimizer update, including on graph replay.
    def step():
        rgb, query, truth, status = buffers
        with torch.autocast("cuda", dtype=amp):
            outputs, _ = model(rgb, query, truncate=truncate)
        loss = objective(outputs, truth, status)
        (loss * (micro / n)).backward()
        with torch.no_grad():
            estimate, vis = objective.decode(outputs)
        return loss.detach(), estimate, vis

    model.train()
    started = perf_counter()
    if graph:
        # Warm up allocator and kernels without updating parameters. Capture a fixed
        # microbatch computation. Only the input buffers change between replays.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                optimizer.zero_grad(set_to_none=False)
                step()
        torch.cuda.current_stream().wait_stream(stream)
        capture = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=False)
        with torch.cuda.graph(capture):
            results = step()

    warmup = max(1, round(.05 * steps))
    visible = labels[:, 1:] == 0
    moving_xy = torch.empty_like(positions)
    moving_vis = torch.empty_like(labels)
    best = float("inf")
    ledger = output / "optimization.csv"
    with ledger.open("w", newline="", encoding="utf-8") as handle:
        log = csv.writer(handle)
        log.writerow(["step", "lr", "loss", "grad_norm", "mean_px224", "vis_accuracy", "seconds"])
        for k in range(1, steps + 1):
            factor = k / warmup if k <= warmup else .5 + .5 * cos(pi * (k-warmup)/(steps-warmup))
            lr = 3e-4 * factor
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=False)
            total = torch.zeros((), device=device)
            for start in range(0, n, micro):
                cut = slice(start, start + micro)
                for buf, x in zip(buffers, batch):
                    buf.copy_(x[cut])
                if graph:
                    capture.replay()
                    loss, xy, vis = results
                else:
                    loss, xy, vis = step()
                total.add_(loss * (micro / n))
                moving_xy[cut].copy_(xy)
                moving_vis[cut].copy_(vis)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            errors = (moving_xy[:, 1:] - positions[:, 1:]).norm(dim=-1)
            mean = errors[visible].mean().item()
            accuracy = (moving_vis[:, 1:] == labels[:, 1:]).float().mean().item()
            seconds = perf_counter() - started
            log.writerow([k, lr, total.item(), float(norm), mean, accuracy, seconds])
            handle.flush()
            if k <= 3 or k % 10 == 0 or k == steps:
                print(f"Step {k:3d}   loss {total.item():.4f}   error {mean:.3f} px224"
                      f"   visibility {accuracy:.2%}   {seconds:.1f}s", flush=True)
            # Predictions above correspond to the pre-update parameters.
            metric = mean + 40 * (1 - accuracy)
            if metric < best and (k <= 2 or mean < 3 or k % 5 == 0 or k == steps):
                best = metric
                torch.save(model.state_dict(), output / "tracker.pt")
                (output / "checkpoint.json").write_text(json.dumps(dict(
                    step=k, updates=k-1, mean_px224=mean, visibility_accuracy=accuracy)))
            if mean < 1.45 and accuracy > .99 and (metric <= best):
                break
            optimizer.step()
    torch.cuda.synchronize()
    details = dict(precision=str(amp), total_seconds=perf_counter()-started, steps=k,
                   memory_mib=torch.cuda.max_memory_allocated()/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    return details
