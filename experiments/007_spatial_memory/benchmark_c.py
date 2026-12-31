"""Measure batch-one latency for a frozen 007-C model on validation RGB."""

import json
from time import perf_counter

import cv2
import numpy as np
import torch

from network import Tracker
from objective import Objective


@torch.inference_mode()
def benchmark(out, data):
    """Time an in-memory frame through decoded coordinates synchronized to CPU."""
    torch.set_num_threads(3)
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    epoch = selection["selected"]["epoch"]
    model = Tracker().cuda().eval()
    model.load_state_dict(torch.load(out / f"epoch_{epoch:02d}.pt", weights_only=True, map_location="cuda"))
    objective = Objective(torch.ones(3)).cuda()
    times = []
    offset = np.array([0., 49.], np.float32)
    # Warm up on a separate clip. Exclude file reads and initial click acquisition.
    for index in (8, *range(8)):
        with np.load(data / "val" / f"clip_{index:04d}.npz") as clip:
            frames = clip["rgb"]
            clicks = torch.from_numpy((clip["xy"][:1] + .5) * .35 - .5 + offset).cuda()
        carry = None
        torch.cuda.synchronize()
        for frame in frames:
            start = perf_counter()
            reduced = cv2.resize(frame, (224, 126), interpolation=cv2.INTER_AREA)
            padded = cv2.copyMakeBorder(reduced, 49, 49, 0, 0, cv2.BORDER_CONSTANT)
            rgb = torch.from_numpy(padded).cuda().permute(2, 0, 1).float() / 127.5 - 1
            output, carry = model(rgb[None, None], clicks, carry)
            xy, vis = objective.decode(output)
            points = (xy[0, 0].cpu().numpy() + .5 - offset) / .35 - .5
            states = vis[0, 0].cpu().numpy()
            elapsed = perf_counter() - start
            if not np.isfinite(points).all() or states.shape != (4,):
                raise ValueError("Invalid decoded output")
            if index != 8:
                times.append(elapsed)
    milliseconds = np.asarray(times) * 1000
    result = dict(epoch=epoch, gpu=torch.cuda.get_device_name(), precision="FP32", batch=1, anchors=4,
                  input_rgb=[360, 640, 3], split="val", clips=list(range(8)), frames=len(times),
                  warmup_clip=8, fps=1 / np.mean(times), mean_ms=milliseconds.mean(),
                  median_ms=np.median(milliseconds), p95_ms=np.percentile(milliseconds, 95),
                  scope="In-memory RGB through CPU outputs. Excludes capture, disk, Godot and display.")
    report = json.dumps(result, allow_nan=False, indent=2)
    (out / "latency.json").write_text(report, encoding="utf-8")
    print(report)
