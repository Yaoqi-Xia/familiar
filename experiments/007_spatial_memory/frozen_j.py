"""J2 frozen visual interventions. J2-D shifts the marker, J3-D adds a Body Token."""

import json
import time

import cv2
import numpy as np
import torch

if __package__:
    from . import cache_j, data_h, model_j as j, prepare_j, score_j, tracks_h
else:
    import cache_j, data_h, model_j as j, prepare_j, score_j, tracks_h


OUT = j.OUT / "frozen"
SHIFT = np.array([20., 0.], dtype=np.float32)


def cache_inputs(arm, ids):
    features = [np.load(cache_j.cache_file(arm+"0", "val", i))[:, :582] for i in ids]
    return torch.as_tensor(np.stack(features), device="cuda")


def shifted_inputs(front, tail, i, foot, diameter):
    raw = cache_j.read_rgb("val", i)
    images = cache_j.resized(raw[1:], foot + SHIFT, diameter, "C")
    return np.concatenate([cache_j.compute(front, tail, images[s:s+32], None)[1]
                           for s in range(0, len(images), 32)])


def save(arm, ids, result, cues, foot, diameter):
    xy, conf = result[0].cpu().numpy(), result[1].sigmoid().cpu().numpy()
    valid = j.valid(xy, conf, cues)
    if not np.isfinite(xy).all() or not np.isfinite(conf).all():
        raise FloatingPointError(f"Invalid frozen outputs for {arm}, {ids}")
    for i, p, c, ok, b, d in zip(ids, xy, conf, valid, foot, diameter, strict=True):
        tracks_h.save(tracks_h.path(OUT/arm/"val", i), xy=p, conf=c, valid=ok, foot=b, diameter=d)
    return xy


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    front, tail, motion = j.build()
    start = time.perf_counter()
    clean_error, marker_delta, control_error = [], [], []
    diameters = []
    for first in range(0, j.SIZES["val"], 32):
        ids = range(first, min(first+32, j.SIZES["val"]))
        inputs = data_h.stack([prepare_j.sample("val", i) for i in ids], "cuda")
        feet, diam = j.plan(motion.h, inputs)
        cues = inputs["cue"].cpu().numpy()
        diameters.append(diam)
        zero = np.zeros_like(diam)
        ref = save("H3", ids, motion.h(inputs, "H3"), cues, feet, zero)
        for arm in "ABC":
            feats = cache_inputs(arm, ids)
            d = dict(A=zero, B=np.full_like(diam, 24.), C=diam)[arm]
            xy = save(arm, ids, motion(inputs, feats), cues, feet, d)
            if arm == "A":
                clean_error.append(np.abs(xy-ref))
                # Compare the two implementations on exactly the same unrounded features.
                shared = dict(inputs)
                shared["visual"] = torch.cat((inputs["visual"][:, :1], feats[:, :, :198]), dim=1)
                bank = inputs["bank"].clone()
                bank[:, 1:, :, 7:] = feats[:, :-1, 198:].reshape(len(ids), -1, 32, 12)
                shared["bank"] = bank
                control_error.append(np.abs(xy-motion.h(shared, "H3")[0].cpu().numpy()))
            if arm == "C":
                perspective = xy
        shifted = [shifted_inputs(front, tail, i, b, d)
                   for i, b, d in zip(ids, feet, diam, strict=True)]
        xy = save("D", ids, motion(inputs, torch.as_tensor(np.stack(shifted), device="cuda")),
                  cues, feet+SHIFT, diam)
        marker_delta.append(xy-perspective)
        print("J2 validation", ids.stop, round(time.perf_counter()-start, 2), flush=True)
    delta = np.concatenate(marker_delta)
    errors = np.concatenate(clean_error)
    report = score_j.score(OUT, splits=("val",))
    report["diagnostics"] = dict(
        j2_d_shift_px=SHIFT.tolist(),
        shared_feature_max_abs_px=float(np.max(control_error)),
        clean_rgb_vs_cached_h3_max_abs_px=float(errors.max()),
        clean_rgb_vs_cached_h3_mean_displacement_px=float(np.linalg.norm(errors, axis=-1).mean()),
        diameter_p05_p50_p95_px=np.percentile(np.concatenate(diameters), [5, 50, 95]).tolist(),
        shifted_minus_perspective_mean_dx_px=float(delta[..., 0].mean()),
        shifted_minus_perspective_mean_distance_px=float(np.linalg.norm(delta, axis=-1).mean()),
        peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,
        seconds=time.perf_counter()-start)
    if report["diagnostics"]["shared_feature_max_abs_px"] >= .005:
        raise ValueError("J and H graph disagree on shared features")
    tmp = OUT/"scores.part.json"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUT/"scores.json")
    print(report["diagnostics"], flush=True)


if __name__ == "__main__":
    evaluate()
