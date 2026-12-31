"""Diagnostic plates and 15 Hz replays of synthetic point tracks."""

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_INK = "#142939"
_PAPER = "#f6f8fa"
_GRAY = "#50677b"
_TEAL = "#006f67"
_RING = "#59fbe6"
_CROSS = "#ffbf45"
_RED = "#aa333a"
_STATE = ("Visible", "Occluded", "Outside")
_BAR = ("#168e86", "#cc5982", "#68758a")
_IDS = "ABCD"


@lru_cache(None)
def _font(size, bold):
    names = ("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _text(d, x, y, value, size=16, color=_INK, bold=False, anchor="lm"):
    d.text((x, y), value, color, _font(size, bold), anchor)


def _ring(d, x, y, hidden=False):
    arcs = range(0, 360, 90) if hidden else (0,)
    for r, width, color in ((11, 6, _INK), (9, 2, _RING)):
        for start in arcs:
            d.arc((x-r, y-r, x+r, y+r), start, start + (63 if hidden else 360), color, width)


def _cross(d, x, y):
    for width, color in ((6, _INK), (3, _CROSS)):
        for sign in (-1, 1):
            d.line((x-5, y-5*sign, x+5, y+5*sign), color, width)


def _overlay(rgb, xy, vis, pred, focus=None):
    """Only draw estimates for visible targets or false positive detections."""
    image = Image.fromarray(rgb)
    d = ImageDraw.Draw(image)
    for j in range(4) if focus is None else (focus,):
        actual = vis[j] != 2 and np.isfinite(xy[j]).all()
        estimate = pred is not None and (vis[j] == 0 or pred[1][j] == 0)
        estimate = estimate and np.isfinite(pred[0][j]).all()
        if not actual and not estimate:
            continue
        if actual:
            x, y = np.rint(xy[j]).astype(int).tolist()
        if estimate:
            u, v = np.rint(pred[0][j]).astype(int).tolist()
            if actual and np.hypot(x-u, y-v) > 12:
                d.line((x, y, u, v), _INK, 4)
                d.line((x, y, u, v), _CROSS, 2)
            if not actual:
                x, y = u, v
        if actual:
            _ring(d, x, y, vis[j] == 1)
        if estimate:
            _cross(d, u, v)
        if focus is None and 0 <= x < 640 and 0 <= y < 360:
            tx, ty = x + (16 if x < 610 else -16), y + (-16 if y > 30 else 16)
            d.ellipse((tx-10, ty-10, tx+10, ty+10), _INK)
            _text(d, tx, ty-1, _IDS[j], 14, "white", True, "mm")
    return image


def _legend(d, x, y, model):
    _ring(d, x, y)
    _text(d, x+19, y, "Ground truth", 16)
    _ring(d, x+151, y, True)
    _text(d, x+170, y, "Occluded projection", 16)
    if model:
        _cross(d, x+353, y)
        _text(d, x+370, y, "Prediction", 16)


def _load(folder, i):
    with np.load(folder / f"clip_{i:02}.npz") as clip:
        name = str(clip["kind"].item()).replace("_", " ").capitalize()
        return name, clip["rgb"], clip["xy"], clip["vis"].astype(int)


def _frame(i, t, name, rgb, xy, vis, pred):
    image = Image.new("RGB", (1024, 512), _PAPER)
    d = ImageDraw.Draw(image)
    model = pred is not None
    title = "007-B   /   Training replay" if model else "007-A   /   Simulation labels"
    _text(d, 24, 29, title, 24, _INK, True)
    _text(d, 24, 60, f"Clip {i:02}     /     {name}", 17, _TEAL, True)
    _text(d, 664, 60, f"Frame {t:02}    ·    {t / 15:.2f} s", 16, _GRAY, anchor="rm")
    _text(d, 1000, 28, "FAMILIAR     /     SPATIAL MEMORY", 16, _TEAL, True, "rm")
    image.paste(_overlay(rgb, xy, vis[t], pred), (24, 84))
    d.rectangle((24, 444, 663, 448), "#d4dfe5")
    d.rectangle((24, 444, 23+round((t+1)*640/48), 448), _TEAL)
    _legend(d, 36, 478, model)
    _text(d, 1000, 478, "640 × 360 px    /    15 Hz", 16, _GRAY, anchor="rm")

    _text(d, 690, 95, "ID", 15, _GRAY)
    _text(d, 730, 95, "Truth", 15, _GRAY)
    if model:
        _text(d, 831, 95, "Model", 15, _GRAY)
        _text(d, 1000, 95, "Error", 15, _GRAY, anchor="rm")
    else:
        _text(d, 1000, 95, "Image position (px)", 15, _GRAY, anchor="rm")
    for j, state in enumerate(vis[t]):
        y = 132 + 40*j
        d.line((690, y-19, 1000, y-19), "#d4dfe5")
        _text(d, 690, y, _IDS[j], 17, _INK, True)
        _text(d, 730, y, _STATE[state], 16, _INK)
        if model:
            estimate = pred[1][j]
            _text(d, 831, y, _STATE[estimate], 16, _RED if estimate != state else _TEAL, True)
            err = np.linalg.norm(pred[0][j] - xy[j])
            info = f"{err:.1f} px" if state == 0 and t else "—"
        else:
            info = f"{xy[j, 0]:.0f},  {xy[j, 1]:.0f}" if state != 2 else "—"
        _text(d, 1000, y, info, 16, _GRAY, anchor="rm")
    _text(d, 690, 293, "Ground truth across 48 frames", 17, _INK, True)
    for j in range(4):
        y = 329 + j*22
        _text(d, 690, y, _IDS[j], 14, _GRAY, True)
        for k, state in enumerate(vis[:, j]):
            x = 712 + 6*k
            d.rectangle((x, y-6, x+5, y+6), _BAR[state])
    x = 712 + 6*t
    d.rectangle((x-1, 318, x+6, 406), outline=_INK, width=2)
    d.line((x+2, 320, x+2, 404), "white", 2)
    for j, label in enumerate(_STATE):
        x = 690 + 106*j
        d.rectangle((x, 427, x+10, 437), _BAR[j])
        _text(d, x+16, 432, label, 15, _GRAY)
    return image


def _movie(path, frames):
    ffmpeg = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if ffmpeg:
        args = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "1024x512", "-r", "15", "-i", "-", "-an", "-c:v", "libx264",
                "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path.with_suffix(".mp4"))]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for frame in frames:
                proc.stdin.write(frame.tobytes())
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, args)
    else:
        next(frames).save(path.with_suffix(".webp"), save_all=True, append_images=frames,
                          loop=0, duration=1000/15, quality=85, method=1)


def _replay(data_dir, predictions=None):
    for i in range(8):
        name, rgb, xy, vis = _load(data_dir, i)
        for t in range(48):
            pred = None if predictions is None else (predictions[0][i, t], predictions[1][i, t])
            yield _frame(i, t, name, rgb[t], xy[t], vis, pred)


def save_data_preview(data_dir: Path, out: Path):
    """Show one representative frame per clip and play clips 00 through 07."""
    out.mkdir(exist_ok=True, parents=True)
    page = Image.new("RGB", (1376, 1280), _PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 36, "Familiar   /   Spatial memory", 30, _INK, True)
    _text(d, 1352, 36, "007-A     /     SIMULATION LABELS", 18, _TEAL, True, "rm")
    _text(d, 24, 80, "20 clips     ·     48 frames each     ·     4 anchors     ·     15 Hz", 18, _GRAY)
    _legend(d, 1012, 80, False)
    for i in range(20):
        name, rgb, xy, vis = _load(data_dir, i)
        # Favor frames with hidden anchors, breaking ties near the clip midpoint.
        t = int(np.argmax((vis != 0).sum(1)*48 - np.abs(np.arange(48)-24)))
        x, y = 24 + i % 4 * 336, 131 + i // 4 * 228
        _text(d, x, y, f"{i:02}    {name}", 17, _INK, True)
        _text(d, x+320, y, f"Frame {t:02}", 15, _GRAY, anchor="rm")
        panel = _overlay(rgb[t], xy[t], vis[t], None)
        page.paste(panel.resize((320, 180), Image.Resampling.LANCZOS), (x, y+19))
    page.save(out / "data.png")
    _movie(out / "data", _replay(data_dir))


def _cases(vis, est, err):
    """Visible error examples and matched frames bracketing both kinds of return."""
    visible = vis == 0
    visible[:, 0] = False
    median = np.median(err[visible])
    for title, values in (("Typical visible error", -abs(err-median)), ("Largest visible error", err)):
        idx = np.argmax(np.where(visible, values, -np.inf))
        yield title, np.unravel_index(idx, vis.shape)
    for state in (1, 2):
        candidates = []
        for i, k, j in np.argwhere((vis[:, :-1] == state) & visible[:, 1:]):
            first = k
            while first > 0 and vis[i, first-1, j] == state:
                first -= 1
            # Prefer a classification miss in the hidden interval, then the largest return error.
            missed = np.flatnonzero(est[i, first:k+1, j] != state)
            t = first + missed[len(missed)//2] if missed.size else (first+k)//2
            candidates.append((bool(missed.size), err[i, k+1, j], i, j, t, k+1))
        if candidates:
            _, _, i, j, t, back = max(candidates)
            yield ("Occlusion" if state == 1 else "Outside the view"), (i, t, j)
            yield "First visible frame", (i, back, j)


def save_predictions(data_dir: Path, out: Path, xy_pred, vis_pred):
    """Compare fixed identities on training clips, excluding frame zero from errors."""
    out.mkdir(exist_ok=True, parents=True)
    xy_pred, vis_pred = np.asarray(xy_pred), np.asarray(vis_pred, dtype=int)
    if xy_pred.shape != (8, 48, 4, 2) or vis_pred.shape != (8, 48, 4):
        raise ValueError("Predictions must cover 8 clips, 48 frames and 4 anchors")
    xy, vis = [], []
    for i in range(8):
        with np.load(data_dir / f"clip_{i:02}.npz") as clip:
            xy.append(clip["xy"])
            vis.append(clip["vis"])
    xy, vis = np.stack(xy), np.stack(vis).astype(int)
    err = np.linalg.norm(xy_pred - xy, axis=-1)
    cases = list(_cases(vis, vis_pred, err))
    page = Image.new("RGB", (1344, 146 + 452 * (len(cases)//2)), _PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 36, "Familiar   /   Anchor predictions", 30, _INK, True)
    _text(d, 1320, 36, "007-B     /     SIMULATED TRAINING SET", 18, _TEAL, True, "rm")
    _legend(d, 36, 87, True)
    _text(d, 1320, 87, "One anchor per panel    ·    Error on visible targets at 640 × 360 px",
          17, _GRAY, anchor="rm")
    for n, (title, idx) in enumerate(cases):
        i, t, j = idx
        with np.load(data_dir / f"clip_{i:02}.npz") as clip:
            rgb = clip["rgb"][t]
        x, y = 24 + (n % 2)*656, 120 + (n//2)*452
        d.line((x, y, x+640, y), "#c9d5df")
        _text(d, x, y+22, title, 19, _INK, True)
        _text(d, x+640, y+22, f"Clip {i:02}   /   Frame {t:02}   /   Anchor {_IDS[j]}",
              16, _GRAY, anchor="rm")
        pred = xy_pred[i, t], vis_pred[i, t]
        page.paste(_overlay(rgb, xy[i, t], vis[i, t], pred, j), (x, y+44))
        target, estimate = vis[idx], vis_pred[idx]
        _text(d, x, y+422, "Truth    " + _STATE[target], 17, _GRAY)
        _text(d, x+207, y+422, "Model    " + _STATE[estimate], 17,
              _TEAL if target == estimate else _RED, True)
        if target == 0:
            _text(d, x+640, y+422, f"{err[idx]:.2f} px", 18, _INK, True, "rm")
    page.save(out / "predictions.png")
    _movie(out / "predictions", _replay(data_dir, (xy_pred, vis_pred)))
