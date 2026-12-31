"""Paired 007-J open-loop body interventions, restricted to validation or pilot.

The RGB, click, previous history, motion and geometric projection are identical
across conditions until a perturbation occurs. Changing the body never changes
the independent scoring label. An impulse changes one rendered step only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import time

import cv2
import numpy as np
import torch

if __package__:
    from . import cache_j, data_h, model_j, prepare_j, render_j, runtime_j, score_h
else:
    import cache_j, data_h, model_j, prepare_j, render_j, runtime_j, score_h

SHIFTS = (-20, -10, -5, 5, 10, 20)
IMPULSE = 40  # First post-click prediction is step 1.
CASES = ("ordinary", "clean", *(f"dx{x:+}" for x in SHIFTS), "size16", "size36", "blue")
PULSE = "pulse20"
ROI_ONLY = "erase_rgb_keep_roi"
COLOR_ONLY = "keep_rgb_erase_roi"


def paired_effects():
    """Validation-only changes vs the same weights without the intervention."""
    folder = model_j.OUT
    rows = []
    for i in range(prepare_j.COUNTS['val']):
        with np.load(prepare_j.source('val', i)) as sample:
            pair = int(sample['pair'])
            rows.append(dict(cluster=pair if pair >= 0 else -1-i))
    with np.load(folder/'j4_open.npz') as archive:
        truth = archive['truth']
        errors = {k: np.linalg.norm(archive[k][..., :2]-truth, axis=-1)
                  for k in archive.files if k.startswith(('C_', 'D_'))}
    effects = {k: score_h.paired(rows, value, errors[k[0]+'_ordinary'])
               for k, value in errors.items()}
    effects['D-C'] = score_h.paired(rows, errors['D_ordinary'], errors['C_ordinary'])
    (folder/'j4_effects.json').write_text(json.dumps(effects, indent=2, allow_nan=False))


def variants(foot, diameter):
    """Only a rendered location and observed scale are needed to define a variant."""
    result = {"ordinary": (foot, diameter, "red"), "clean": (foot, diameter, "red")}
    for x in SHIFTS:
        result[f"dx{x:+}"] = foot + np.array([x, 0], dtype=np.float32), diameter, "red"
    for size in (16, 36):
        result[f"size{size}"] = foot, diameter * (size / 24), "red"
    result["blue"] = foot, diameter, "blue"
    return result


def localized(raw, clean, points, diameters, color):
    """Render at native resolution. Align crops to the exact 20:7 sampling lattice."""
    images = clean.copy()
    for original, target, (u, v), d in zip(raw, images, points, diameters, strict=True):
        radius = float(d) * .5
        x, y = float(u), float(v) - radius
        if radius <= 0 or not math.isfinite(x+y+radius):
            continue
        a, b = max(0, math.floor((x-radius-2)/20)), min(32, math.ceil((x+radius+2)/20))
        c, e = max(0, math.floor((y-radius-2)/20)), min(18, math.ceil((y+radius+2)/20))
        if b <= a or e <= c:
            continue
        patch = original[c*20:e*20, a*20:b*20]
        # The reference rasterizer subtracts a full-image float32 center
        # from float32 pixel grids. Round before moving into patch coordinates.
        center_y = float(np.float32(y)) - c*20
        frame = render_j.sphere(patch, (x-a*20, center_y+radius), d, color)
        cv2.resize(frame, ((b-a)*7, (e-c)*7), dst=target[c*7:e*7, a*7:b*7],
                   interpolation=cv2.INTER_AREA)
    return images


def render(split, i, foot, diameter, crop):
    raw = cache_j.read_rgb(split, i)[1:]
    clean = cache_j.resized(raw, foot, diameter, "A")
    images = {}
    for name, (xy, d, color) in variants(foot, diameter).items():
        if name in ("ordinary", "clean"):
            file = cache_j.cache_file("C" if name == "ordinary" else "A", split, i)
            if file.exists():
                images[name] = np.load(file)
                continue
        if name == "clean":
            images[name] = clean
        elif crop:
            images[name] = localized(raw, clean, xy, d, color)
        else:
            images[name] = cache_j.resized(raw, xy, d, "C", color)
    return images


def impulse(normal, right):
    """A per-frame feature substitution before any recurrent or delayed reads."""
    result = normal.clone()
    result[IMPULSE-1] = right[IMPULSE-1]
    return result


def frame_reads(front, branches, images, foot, diameter, device):
    """C and D share the frozen prefix and exact RGB. D's ROI follows the marker."""
    result = {arm: {} for arm in branches}
    for name, (xy, d, _) in variants(foot, diameter).items():
        image = torch.as_tensor(images[name], device=device)
        prefix = image.float() if image.dtype == torch.float16 else front(image).half().float()
        grid = torch.as_tensor(model_j.roi(xy, d), device=device)
        for arm, (tail, _) in branches.items():
            feat = tail(prefix, grid if arm == "D" else None)
            if arm == "D" and name in ("ordinary", "clean"):
                blank = feat.clone()
                blank[:, 582:] = 0
                if name == "clean":
                    result[arm][ROI_ONLY] = feat
                    feat = blank
                else:
                    result[arm][COLOR_ONLY] = blank
            result[arm][name] = feat
    for values in result.values():
        values[PULSE] = impulse(values["ordinary"], values["dx+20"])
    return result


def replay(sample, motion, reads):
    features = torch.stack(list(reads.values()))
    data = {key: value.expand(len(reads), *value.shape[1:]) for key, value in sample.items()}
    xy, conf = motion(data, features)[:2]
    output = torch.cat((xy, conf.sigmoid()[..., None]), -1).cpu().numpy()
    if not np.isfinite(output).all():
        raise ArithmeticError("Non-finite intervention prediction")
    return dict(zip(reads, output, strict=True))


def stats(a):
    return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95))}


def summarize(predictions, truth, cue):
    """Retain every post-click step, including low-confidence or off-frame estimates."""
    base = predictions["ordinary"][..., :2]
    norm = lambda a: np.linalg.norm(a, axis=-1)
    base_error = norm(base - truth)
    cases = {}
    for name, values in predictions.items():
        xy = values[..., :2]
        valid = model_j.valid(xy, values[..., 2], cue)
        delta = xy - base
        error = norm(xy-truth)
        cases[name] = dict(error_px=stats(error), invalid=int((~valid).sum()),
                           change_from_ordinary_px=stats(norm(delta)),
                           mean_signed_dx=float(delta[..., 0].mean()),
                           mean_signed_dy=float(delta[..., 1].mean()),
                           mean_error_delta_px=float((error-base_error).mean()))
    follow = {}
    for shift in (5, 10, 20):
        pos, neg = (predictions[f"dx{x:+}"][..., 0] for x in (shift, -shift))
        response = (pos-neg)/(2*shift)
        follow[str(shift)] = dict(mean_signed=float(response.mean()), absolute=stats(abs(response)))
    pulse = predictions[PULSE][..., :2]
    dist = norm(pulse-base)
    start = IMPULSE-1
    before = float(dist[:, :start].max())
    if before > .005:
        raise AssertionError(f"Pre-impulse leakage of {before:.4f} px")
    affected = dist[:, start] > 1.
    recovery = {}
    for t in (0, 1, 5, 15, 30):
        step = start + t
        displacement = dist[:, step]
        err = norm(pulse[:, step] - truth[:, step])
        recovery[str(t)] = dict(
            error_px=stats(err), mean_error_delta_px=float((err-base_error[:, step]).mean()),
            change_from_ordinary_px=stats(displacement),
            mean_signed_dx=float((pulse[:, step, 0]-base[:, step, 0]).mean()),
            within_one_px=int((displacement <= 1.).sum()),
            recovered_among_affected=int(((displacement <= 1.) & affected).sum()))
    return dict(cases=cases, horizontal_follow=follow, pre_impulse_max_px=before,
                affected_at_impulse=int(affected.sum()), recovery_by_lag=recovery)


@torch.inference_mode()
def run(pilot=False, count=None, device="cuda", crop=True):
    split = "pilot" if pilot else "val"
    if not pilot and count is not None:
        raise ValueError("Only the disposable pilot may be truncated")
    n = count if count is not None else prepare_j.COUNTS[split]
    if n < 1 or n > prepare_j.COUNTS[split]:
        raise ValueError(n)
    front, tc, mc = runtime_j.networks("C", device, frozen=pilot)
    fd, td, md = runtime_j.networks("D", device, frozen=pilot)
    for key, value in front.state_dict().items():
        torch.testing.assert_close(fd.state_dict()[key], value, atol=0, rtol=0)
    del fd
    cv2.setNumThreads(1)
    branches = {"C": (tc, mc), "D": (td, md)}
    started = time.perf_counter()
    samples = data_h.stack([prepare_j.sample(split, i) for i in range(n)], device)
    feet, ds = model_j.plan(mc.h, samples)
    testfeet, tdims = model_j.plan(md.h, samples)
    np.testing.assert_allclose(testfeet, feet, rtol=0., atol=.005)
    np.testing.assert_allclose(tdims, ds, rtol=0., atol=.005)
    rows = {arm: [] for arm in branches}
    with ThreadPoolExecutor(2) as pool:
        items = ((split, i, feet[i], ds[i], crop) for i in range(n))
        for i, images in enumerate(cache_j.ordered(pool, render, items, limit=3)):
            data = {k: v[i:i+1] for k, v in samples.items()}
            reads = frame_reads(front, branches, images, feet[i], ds[i], device)
            for arm, (_, motion) in branches.items():
                rows[arm].append(replay(data, motion, reads[arm]))
            if (i+1) % 8 == 0 or i+1 == n:
                print(split, i+1, round(time.perf_counter()-started, 1), flush=True)
    truth = []
    for i in range(n):
        with np.load(prepare_j.source(split, i)) as source:
            truth.append(source["xy"][1:])
    arrays = dict(truth=np.stack(truth), foot=feet, diameter=ds, cue=samples["cue"].cpu().numpy())
    report = dict(split=split, clips=n, steps=n*96, frozen=pilot, aligned_crops=crop,
                  pulse_step_one_indexed=IMPULSE, pulse_shift_px=20,
                  horizontal_follow_definition="(x_plus - x_minus) / (2 * shift)",
                  clean_D="No marker and zeroed ROI token")
    for arm, episodes in rows.items():
        all_conditions = {name: np.stack([e[name] for e in episodes]) for name in episodes[0]}
        report[arm] = summarize(all_conditions, arrays["truth"], arrays["cue"])
        arrays.update({arm + "_" + name: values for name, values in all_conditions.items()})
    report["seconds"] = time.perf_counter()-started
    if str(device).startswith("cuda"):
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    folder = model_j.OUT
    stem = "j4_open_pilot" if pilot else "j4_open"
    folder.mkdir(exist_ok=True, parents=True)
    for suffix in (".npz", ".json"):
        tmp = folder / (stem + ".part" + suffix)
        if suffix == ".npz":
            np.savez(tmp, **arrays)
        else:
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(folder / (stem + suffix))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true", help="Use frozen H3 and disposable pilot data")
    p.add_argument("--count", type=int, help="Limit pilot clips only")
    p.add_argument("--device", default="cuda")
    p.add_argument("--full-rgb", action="store_true", help="Resize the entire frame for each variant")
    args = p.parse_args()
    run(args.pilot, args.count, args.device, not args.full_rgb)
    if not args.pilot:
        paired_effects()
