"""Controlled views of temporal history in the 007-D tracking ablation."""

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_MODELS = ("full", "first", "retrained")
_SPLITS = ("test", "paired", "diverse")
_GROUPS = ("Standard", "Crosshatch", "Diverse")
_LABELS = ("Full C", "C with state reset", "Retrained control")
_DETAILS = ("Recurrent state", "Same weights, restore frame 0", "Fixed reference and current RGB")
_STATE = ("Visible", "Occluded", "Outside")
_COLORS = ("#04776b", "#b45812", "#7349a5")
_BANDS = ("#74c6b6", "#d9698c", "#7789a7")
_INK, _PAPER, _GRAY, _RED = "#142939", "#f6f8fa", "#50677b", "#b02a37"
_RING, _CROSS = "#59fbe6", "#ffbf45"
_WIDTH, _HEIGHT = 1344, 976


def _nearest(mask, values, quantile=.5):
    """Choose the first sample closest to the requested population quantile."""
    target = np.quantile(values[mask], quantile)
    return np.unravel_index(np.argmin(np.where(mask, abs(values - target), np.inf)), mask.shape)


def _examples(truth, error, states):
    """Match inputs across arms and use a symmetric rule for both directions of change."""
    visible = truth == 0
    visible[:, :, 0] = False
    if not np.isfinite(error.mean(axis=1)[visible]).all():
        raise ValueError("Visible targets require finite predictions in all three arms")
    avg = error.mean(axis=1)
    paired = visible[0] & visible[1]
    steady = paired & paired[:, 1:].all(axis=1, keepdims=True)
    match = _nearest(steady if steady.any() else paired, avg[:2].mean(axis=0))
    cases = [("Typical tracking", 0, *match), ("Same track, alternate texture", 1, *match)]

    # The first frame after each interruption is defined solely by the simulator.
    previous = np.roll(truth, 1, axis=2)
    for state, title in ((1, "First frame after occlusion"), (2, "First frame back in view")):
        mask = visible[2] & (previous[2] == state)
        if not mask.any():
            title, mask = "Typical visible frame", visible[2]
        cases.append((title, 2, *_nearest(mask, avg[2])))

    # Compare matched tracks, not peak frame errors. Use only the independent diverse scenes.
    delta = error[2, 2] - error[2, 0]
    count = visible[2].sum(axis=1)
    change = np.where(visible[2], delta, 0).sum(axis=1) / count.clip(min=1)
    for sign in (1, -1):
        side = (count > 0) & (sign * change > 0)
        if side.any():
            i, j = _nearest(side, change)
            same_side = visible[2, i, :, j] & (sign * delta[i, :, j] > 0)
            diff = abs(delta[i, :, j] - change[i, j])
            t = np.argmin(np.where(same_side, diff, np.inf))
            means = error[2, :, i, :, j][:, visible[2, i, :, j]].mean(axis=1)
            title = f"Track error    /    Full C {means[0]:.2f} px    /    Retrained {means[2]:.2f} px"
            cases.append((title, 2, i, t, j))
        else:
            q = .95 if sign > 0 else 1.
            cases.append((f"Visible error, percentile {int(q*100)}", 2, *_nearest(visible[2], avg[2], q)))

    # Diagnostic replays use one fixed-seed draw from errors by any model.
    rng = np.random.default_rng(73)
    for title, mask in (("Occluded but reported visible", (truth == 1) & (states == 0).any(axis=1)),
                        ("Visible but reported hidden", visible & (states != 0).any(axis=1))):
        mask[:, :, 0] = False
        if not mask.any():
            cases.append(("High position error", 2, *_nearest(visible[2], avg[2], .99)))
            continue
        unused = mask.copy()
        for _, s, i, _, _ in cases:
            unused[s, i] = False
        pool = np.argwhere(unused if unused.any() else mask)
        cases.append((title, *pool[rng.integers(len(pool))]))
    return cases


@lru_cache(None)
def _font(size, bold):
    names = ("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _text(draw, x, y, text, size=16, color=_INK, bold=False, anchor="lm"):
    draw.text((x, y), text, color, _font(size, bold), anchor)


def _ring(draw, x, y, hidden=False):
    for r, width, color in ((10, 5, _INK), (8, 2, _RING)):
        for start in range(0, 360, 90) if hidden else (0,):
            draw.arc((x-r, y-r, x+r, y+r), start, start + (63 if hidden else 360), color, width)


def _cross(draw, x, y):
    for width, color in ((6, _INK), (3, _CROSS)):
        for sign in (-1, 1):
            draw.line((x-5, y-5*sign, x+5, y+5*sign), color, width)


def _legend(draw, x, y, hidden=True):
    _ring(draw, x, y)
    _text(draw, x+19, y, "Ground truth")
    if hidden:
        _ring(draw, x+151, y, True)
        _text(draw, x+170, y, "Occluded projection")
        x += 202
    _cross(draw, x+151, y)
    _text(draw, x+169, y, "Prediction")


def _annotate(image, pos, truth, guess, state, query=False):
    """Always show coordinate estimates for visible targets, even if classified hidden."""
    panel = image.copy()
    d = ImageDraw.Draw(panel)
    actual = truth != 2 and np.isfinite(pos).all()
    estimate = not query and (state == 0 or truth == 0) and np.isfinite(guess).all()
    if actual:
        x, y = np.rint(pos).astype(int).tolist()
    if estimate:
        u, v = np.rint(guess).astype(int).tolist()
        if actual and np.hypot(x-u, y-v) > 12:
            d.line((x, y, u, v), _INK, 4)
            d.line((x, y, u, v), _CROSS, 2)
    if actual:
        _ring(d, x, y, truth == 1)
    if estimate:
        _cross(d, u, v)
    return panel


def _crop(image, points, bounds):
    """Choose one crop shared by all models and both textures. Preserve raw pixel units."""
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    for width, height in ((160, 90), (320, 180), (640, 360)):
        size = np.array([width, height])
        if np.all(hi - lo + 24 <= size) or width == 640:
            break
    left, top = np.rint((lo+hi+1-size)/2).clip(0, [640-width, 360-height]).astype(int)
    box = (left, top, left+width, top+height)
    crop = image.crop(box).resize((320, 180), Image.Resampling.LANCZOS)
    transformed = (points + .5 - [left, top]) * (320 / width) - .5
    overview = image.resize((320, 180), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(overview)
    if width < 640:
        rect = (left//2, top//2, (left+width)//2-1, (top+height)//2-1)
        d.rectangle(rect, outline=_INK, width=3)
        d.rectangle(rect, outline="white")
    _ring(d, *np.rint((points[0]+.5)*.5-.5).astype(int).tolist())
    return overview, crop, transformed, width


def _load(data, split, i):
    return np.load(data / _SPLITS[split] / f"clip_{i:04}.npz")


def _plate(data, cases, xy, truth, coords, states, error):
    page = Image.new("RGB", (1376, 1720), _PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 34, "Familiar   /   Temporal memory", 30, _INK, True)
    _text(d, 1352, 34, "007-D     /     SIMULATED TEST", 18, _COLORS[0], True, "rm")
    _legend(d, 36, 78, hidden=False)
    _text(d, 1352, 78, "All examples have visible targets. Red labels mark visibility errors.",
          17, _GRAY, anchor="rm")
    for col, title in enumerate(("Camera view", *_LABELS)):
        x = 24+336*col
        _text(d, x, 117, title, 20, _COLORS[col-1] if col else _INK, True)
        _text(d, x, 144, _DETAILS[col-1] if col else "White outline marks the crop", 16, _GRAY)
    for row, (title, s, i, t, j) in enumerate(cases[:6]):
        y = 168+247*row
        d.line((24, y, 1352, y), "#c9d5df")
        _text(d, 24, y+18, title, 18, _INK, True)
        info = f"{_GROUPS[s]}    /    Clip {i:04}    /    Frame {t:02}    /    Anchor {'ABCD'[j]}"
        _text(d, 1352, y+18, info, 16, _GRAY, anchor="rm")
        with _load(data, s, i) as clip:
            source = Image.fromarray(clip["rgb"][t])
        points = np.vstack((xy[s, i, t, j], coords[s, :, i, t, j]))
        bounds = np.vstack((points, coords[1-s, :, i, t, j])) if row < 2 else points
        overview, crop, relative, width = _crop(source, points, bounds)
        page.paste(overview, (24, y+34))
        _text(d, 24, y+231, "Truth    Visible", 16, _INK, True)
        _text(d, 344, y+231, f"{width} × {width*9//16} px crop", 16, _GRAY, anchor="rm")
        for m in range(3):
            x = 360 + 336*m
            state = states[s, m, i, t, j]
            panel = _annotate(crop, relative[0], 0, relative[m+1], state)
            page.paste(panel, (x, y+34))
            _text(d, x, y+231, _STATE[state], 16, _RED if state else _INK, True)
            _text(d, x+320, y+231, f"{error[s,m,i,t,j]:.2f} px", 16, _INK, True, "rm")
    _text(d, 24, 1672, "Errors use the original 640 × 360 frame. Each row uses one crop for all three estimates.",
          16, _GRAY)
    _text(d, 24, 1696, "Track means compare Full C with the retrained control across visible frames. "
          "Values under each crop refer to the displayed frame.", 16, _GRAY)
    return page


def _history(truth, states, error):
    """Share one error scale across arms. Break lines during invisible intervals."""
    chart = Image.new("RGB", (640, 360), _PAPER)
    d = ImageDraw.Draw(chart)
    visible = truth == 0
    visible[0] = False
    ceiling = max(5, 5 * np.ceil(error[:, visible].max()/5))
    for fraction in (0, .5, 1):
        y = 150 - 132*fraction
        d.line((110, y, 628, y), "#cad6e2")
        _text(d, 95, y, f"{ceiling*fraction:g} px", 15, _GRAY, anchor="rm")
    for m in range(3):
        for k in np.flatnonzero(visible):
            x = 110 + 11*k
            y = 150 - 132*error[m,k]/ceiling
            if visible[k-1]:
                y0 = 150 - 132*error[m,k-1]/ceiling
                d.line((x-11, y0, x, y), _COLORS[m], 3)
            d.ellipse((x-1, y-1, x+1, y+1), _COLORS[m])
    _text(d, 0, 172, "Frame", 15, _GRAY)
    for k in (0, 12, 24, 36, 47):
        _text(d, 110+11*k, 172, f"{k:02}", 15, _GRAY, anchor="mm")
    for m, label in enumerate(("Truth", "Full C", "Reset", "Retrained")):
        y = 206 + 32*m
        _text(d, 0, y, label, 16, _COLORS[m-1] if m else _INK, True)
        for k, state in enumerate(truth if m == 0 else states[m-1]):
            x = 110 + 11*k
            d.rectangle((x-5, y-9, x+5, y+9), _BANDS[state] if k or not m else "#dfe5ec")
    for n, state in enumerate(_STATE):
        x = 104 + 175*n
        d.rectangle((x, 334, x+12, 346), _BANDS[n])
        _text(d, x+19, 340, state, 16, _GRAY)
    return chart


def _frames(data, cases, xy, truth, coords, states, error):
    for seq, (title, s, i, focus, j) in enumerate(cases, 1):
        with _load(data, s, i) as clip:
            frames = clip["rgb"]
            kind = str(clip["kind"].item()).replace("_", " ").capitalize()
        base = Image.new("RGB", (_WIDTH, _HEIGHT), _PAPER)
        d = ImageDraw.Draw(base)
        _text(d, 24, 28, f"{_GROUPS[s]}    /    Clip {i:04}    /    {kind}", 24, _INK, True)
        _text(d, 1320, 28, f"007-D     /     SIMULATED TEST      {seq:02} of {len(cases):02}",
              17, _COLORS[0], True, "rm")
        _text(d, 1320, 64, f"Focus frame {focus:02}    /    {title}", 17, _GRAY, anchor="rm")
        d.line((24, 85, 1320, 85), "#c9d5df")
        _text(d, 680, 524, f"Anchor {'ABCD'[j]}    /    Error while visible", 19, _INK, True)
        _text(d, 1320, 524, "48 frames    /    15 Hz", 16, _GRAY, anchor="rm")
        base.paste(_history(truth[s, i, :, j], states[s, :, i, :, j], error[s, :, i, :, j]), (680, 547))
        _legend(d, 36, 946)
        _text(d, 1320, 946, "Red marks a visibility error. Distances use the original 640 × 360 frame.",
              16, _GRAY, anchor="rm")
        for t, frame in enumerate(frames):
            page = base.copy()
            d = ImageDraw.Draw(page)
            actual = truth[s, i, t, j]
            _text(d, 24, 64, f"Frame {t:02}    ·    Anchor {'ABCD'[j]}    ·    Truth    {_STATE[actual]}",
                  19, _COLORS[0], True)
            source = Image.fromarray(frame)
            for m, label in enumerate(("Full C    /    Recurrent", "C    /    Restore frame 0",
                                       "Retrained    /    Fixed reference")):
                x, y = 24+656*(m % 2), 135+412*(m // 2)
                guess, state = coords[s, m, i, t, j], states[s, m, i, t, j]
                tile = _annotate(source, xy[s, i, t, j], actual, guess, state, query=t == 0)
                page.paste(tile, (x, y))
                d.rectangle((x, y-31, x+5, y-15), _COLORS[m])
                _text(d, x+13, y-23, label, 19, _COLORS[m], True)
                _text(d, x+457, y-23, _STATE[state] if t else "Query", 19,
                      _RED if t and state != actual else _INK, True, "mm")
                value = f"{error[s,m,i,t,j]:.2f} px" if t and actual == 0 else "—"
                _text(d, x+640, y-23, value, 19, _INK, True, "rm")
            cursor = 790 + 11*t
            for top, bottom in ((557, 703), (739, 863)):
                d.line((cursor, top, cursor, bottom), "white", 5)
                d.line((cursor, top, cursor, bottom), _INK, 2)
            d.rectangle((24, 914, 1319, 918), "#d1dce4")
            d.rectangle((24, 914, 23+27*(t+1), 918), _COLORS[0])
            x = 37+27*focus
            d.rectangle((x-2, 911, x+2, 921), _INK)
            yield page


def save_test(out: Path, data: Path, predictions: dict[str, dict[str, tuple]]):
    """Render the three frozen outputs without running a model."""
    ffmpeg = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Set FFMPEG_BINARY to an FFmpeg build with libx264")
    coords, states = (
        np.stack([[predictions[m][s][key] for m in _MODELS] for s in _SPLITS])
        for key in (0, 1)
    )
    if states.shape != (3, 3, 64, 48, 4) or coords.shape != states.shape+(2,):
        raise ValueError("Each arm and split needs 64 clips, 48 frames and 4 anchors")
    if not np.isin(states, (0, 1, 2)).all():
        raise ValueError("Expected model classes 0, 1 or 2")
    states = states.astype(int)
    xy = np.empty((3, 64, 48, 4, 2))
    truth = np.empty(xy.shape[:-1], dtype=int)
    for s in range(3):
        for i in range(64):
            with _load(data, s, i) as clip:
                xy[s, i], truth[s, i] = clip["xy"], clip["vis"]
    if not np.array_equal(truth[0], truth[1]) or not np.allclose(xy[0], xy[1], equal_nan=True):
        raise ValueError("Standard and crosshatch clips require identical labels and geometry")
    error = np.linalg.norm(coords-xy[:, None], axis=-1)
    cases = _examples(truth, error, states)
    args = data, cases, xy, truth, coords, states, error
    out.mkdir(parents=True, exist_ok=True)
    _plate(*args).save(out / "examples.png")
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{_WIDTH}x{_HEIGHT}", "-r", "15", "-i", "-", "-an", "-c:v", "libx264",
           "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out / "replay.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for page in _frames(*args):
            proc.stdin.write(page.tobytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
