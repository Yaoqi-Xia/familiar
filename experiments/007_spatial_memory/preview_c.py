"""Learning curves and diagnostic examples for Familiar's 007-C simulation test."""

import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_INK, _PAPER, _GRAY = "#142939", "#f6f8fa", "#50677b"
_TEAL, _RED = "#006f67", "#aa333a"
_RING, _CROSS = "#59fbe6", "#ffbf45"
_STATE = ("Visible", "Occluded", "Outside")
_SPLIT = ("Standard test scenes", "Crosshatch absent from training")
_IDS = "ABCD"


def save_curves(out: Path):
    """Show logged epoch metrics and the first minimum validation score."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    with (out / "history.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No epochs in history.csv")

    def values(field):
        return np.array([float(row[field]) for row in rows])

    epochs = values("epoch").astype(int)
    scores = values("val_score")
    best = int(np.argmin(scores))
    fig = Figure(figsize=(12, 8), dpi=130, facecolor=_PAPER)
    FigureCanvasAgg(fig)
    fig.text(.045, .927, "Familiar   /   Learning curves", fontsize=19, weight="bold", color=_INK)
    fig.text(.95, .93, "007-C     /     SIMULATION", fontsize=11, weight="bold", color=_TEAL, ha="right")
    fig.text(.045, .873, f"Selected epoch {epochs[best]}   ·   Lowest validation score {scores[best]:.3f}"
             "   ·   Dashed lines mark the selected epoch", fontsize=11, color=_GRAY)
    panels = [
        ("Mean position error", "px", [("Training", values("train_mean_px224"), "#587098"),
                                         ("Validation", values("val_mean_px224"), _TEAL)]),
        ("95th percentile position error", "px", [("Validation", values("val_p95_px224"), "#7251a2")]),
        ("Visibility accuracy", "%", [("Validation", 100 * values("val_acc"), "#1269a3")]),
        ("Checkpoint score", "", [("Validation", scores, "#ab5421")]),
    ]
    for k, (title, unit, series) in enumerate(panels):
        x, y = .085 + .49*(k % 2), .545 - .375*(k // 2)
        ax = fig.add_axes([x, y, .375, .215], facecolor=_PAPER)
        ax.set_title(title, loc="left", fontsize=13, color=_INK, weight="bold", pad=29)
        ax.axvline(epochs[best], color=_GRAY, linewidth=1, linestyle=(0, (3, 3)))
        for n, (label, curve, color) in enumerate(series):
            ax.plot(epochs, curve, color=color, linewidth=2, marker="o", markersize=3)
            ax.scatter(epochs[best], curve[best], color=color, edgecolor="white", s=70, zorder=4)
            ax.text(n*.46, 1.065, f"{label}  {curve[best]:.2f} {unit}".strip(),
                    transform=ax.transAxes, fontsize=10, color=color, weight="bold")
        ax.set_xlim(epochs[0]-.3, epochs[-1]+.3)
        ax.set_xticks(epochs if len(epochs) <= 16 else epochs[::len(epochs)//12+1])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if unit == "%":
            ax.set_ylim(max(0, np.floor(values("val_acc").min() * 100) - 3), 100)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            records = [out / f"val_{epoch:02d}.json" for epoch in epochs]
            if all(p.is_file() for p in records) and all(
                np.asarray(json.loads(p.read_text(encoding="utf-8"))["confusion_matrix"])[:, 1:].sum() == 0
                for p in records
            ):
                ax.text(.03, .12, "Every point was classified as visible.", transform=ax.transAxes,
                        color=_RED, fontsize=10)
        ax.grid(axis="y", color="#d1dce4", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9, colors=_GRAY, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Epoch", fontsize=10, color=_GRAY, labelpad=5)
        ax.margins(y=.1)
    fig.text(.045, .046, "Position errors use the 224-pixel input scale.  "
             "Values above each curve refer to the selected checkpoint.", fontsize=10, color=_GRAY)
    fig.savefig(out / "curves.png")


def _examples(vis, err, start, stop):
    """Four different clips per split. Pick the worst visible error before other cases."""
    visible = vis == 0
    visible[:, 0] = False
    visible[:start] = visible[stop:] = False
    eligible = visible.copy()
    median = np.median(err[visible])

    def pick(title, mask, priority):
        if not (mask & eligible).any():
            title, mask = "Additional visible example", visible
        flat = np.argmax(np.where(mask & eligible, priority, -np.inf))
        i, t, j = np.unravel_index(flat, visible.shape)
        eligible[i] = False
        return title, i, t, j

    worst = pick("Largest visible error", visible, err)
    returns = [pick(title, np.roll(vis, 1, axis=1) == state, err)
               for state, title in ((1, "First frame after occlusion"), (2, "First frame back in view"))]
    typical = pick("Near-median visible error", visible, -abs(err - median))
    return [typical, worst, *returns]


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
    for r, width, color in ((11, 6, _INK), (9, 2, _RING)):
        for start in range(0, 360, 90) if hidden else (0,):
            d.arc((x-r, y-r, x+r, y+r), start, start + (63 if hidden else 360), color, width)


def _cross(d, x, y):
    for width, color in ((6, _INK), (3, _CROSS)):
        for sign in (-1, 1):
            d.line((x-5, y-5*sign, x+5, y+5*sign), color, width)


def _legend(d, x, y):
    _ring(d, x, y)
    _text(d, x+19, y, "Ground truth")
    _ring(d, x+151, y, True)
    _text(d, x+170, y, "Occluded projection")
    _cross(d, x+354, y)
    _text(d, x+372, y, "Prediction")


def _overlay(rgb, xy, vis, pred, states, focus=None):
    """Always show estimated coordinates on visible targets, even classification misses."""
    image = Image.fromarray(rgb)
    d = ImageDraw.Draw(image)
    for j in range(4) if focus is None else (focus,):
        actual = vis[j] != 2 and np.isfinite(xy[j]).all()
        estimate = (vis[j] == 0 or states[j] == 0) and np.isfinite(pred[j]).all()
        if not actual and not estimate:
            continue
        x, y = np.rint(xy[j] if actual else pred[j]).astype(int).tolist()
        if estimate:
            u, v = np.rint(pred[j]).astype(int).tolist()
            if np.hypot(x-u, y-v) > 12:
                d.line((x, y, u, v), _INK, 4)
                d.line((x, y, u, v), _CROSS, 2)
        if actual:
            _ring(d, x, y, vis[j] == 1)
        if estimate:
            _cross(d, u, v)
        if focus is None and 0 <= x < 640 and 0 <= y < 360:
            tx, ty = x + (16 if x < 610 else -16), y + (-16 if y > 30 else 16)
            d.ellipse((tx-10, ty-10, tx+10, ty+10), _INK)
            _text(d, tx, ty-1, _IDS[j], 14, "white", True, "mm")
    return image


def _plate(data, cases, xy, vis, pred, states, err):
    page = Image.new("RGB", (1344, 1984), _PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 35, "Familiar   /   Spatial memory", 30, _INK, True)
    _text(d, 1320, 35, "007-C     /     SIMULATED TEST", 18, _TEAL, True, "rm")
    _legend(d, 36, 85)
    _text(d, 1320, 85, "All targets shown are visible. Crosses include predictions classified as hidden.",
          17, _GRAY, anchor="rm")
    for k, (title, i, t, j) in enumerate(cases):
        split = int(i >= 48)
        x, y = 24 + split * 656, 157 + (k % 4)*450
        if k % 4 == 0:
            _text(d, x, 130, _SPLIT[split], 21, _TEAL, True)
        d.line((x, y, x+640, y), "#c9d5df")
        _text(d, x, y+22, title, 19, _INK, True)
        _text(d, x+640, y+22, f"Clip {i:04}   /   Frame {t:02}   /   Anchor {_IDS[j]}",
              16, _GRAY, anchor="rm")
        with np.load(data / f"clip_{i:04}.npz") as clip:
            rgb = clip["rgb"][t]
        page.paste(_overlay(rgb, xy[i,t], vis[i,t], pred[i,t], states[i,t], j), (x, y+44))
        state, distance = states[i,t,j], err[i,t,j]
        _text(d, x, y+422, "Model    " + _STATE[state], 17, _RED if state else _TEAL, True)
        _text(d, x+640, y+422, f"{distance:.2f} px at 640    /    {distance*224/640:.2f} px at 224",
              17, _INK, True, "rm")
    return page


def _timeline(d, dist, truth, j, t):
    """Plot a single anchor's error. Gaps are hidden frames, never zero error."""
    valid = truth == 0
    valid[0] = False
    limit = max(1, int(np.ceil(dist[valid].max())))
    _text(d, 690, 295, f"Anchor {_IDS[j]}    /    Position error", 17, _INK, True)
    _text(d, 1000, 295, f"0–{limit} px", 15, _GRAY, anchor="rm")
    d.rectangle((701, 321, 988, 402), "#e3eaef")
    for k in range(1, 48):
        x = 704 + 6*k
        if not valid[k]:
            d.rectangle((x-3, 321, x+2, 402), "#e6b2c3" if truth[k] == 1 else "#a0aec0")
            continue
        y = round(402 - 81 * dist[k] / limit)
        if valid[k-1]:
            d.line((x-6, prev, x, y), _TEAL, 3)
        d.ellipse((x-1, y-1, x+1, y+1), _TEAL)
        prev = y
    x = 704 + 6*t
    d.line((x, 315, x, 408), _INK, 2)
    for n, shade in enumerate((_TEAL, "#e6b2c3", "#a0aec0")):
        x = 690 + 106*n
        d.rectangle((x, 427, x+10, 437), shade)
        _text(d, x+16, 432, _STATE[n], 15, _GRAY)


def _replay(data, cases, xy, vis, pred, states, err):
    for title, i, key, j in cases:
        with np.load(data / f"clip_{i:04}.npz") as clip:
            rgb = clip["rgb"]
            kind = str(clip["kind"].item()).replace("_", " ").capitalize()
        for t in range(48):
            page = Image.new("RGB", (1024, 512), _PAPER)
            d = ImageDraw.Draw(page)
            _text(d, 24, 29, _SPLIT[int(i >= 48)], 24, _INK, True)
            _text(d, 24, 60, f"Clip {i:04}     /     {kind}", 17, _TEAL, True)
            _text(d, 664, 60, f"Frame {t:02}    ·    {t/15:.2f} s", 16, _GRAY, anchor="rm")
            _text(d, 1000, 28, "007-C     /     SIMULATED TEST", 16, _TEAL, True, "rm")
            page.paste(_overlay(rgb[t], xy[i,t], vis[i,t], pred[i,t], states[i,t]), (24, 84))
            d.rectangle((24, 444, 663, 448), "#d4dfe5")
            d.rectangle((24, 444, 23+round((t+1)*640/48), 448), _TEAL)
            _legend(d, 36, 478)
            _text(d, 1000, 478, f"{title}    /    Anchor {_IDS[j]}    /    Frame {key:02}", 16,
                  _TEAL if t == key else _GRAY, True, "rm")
            for x, label in ((690, "ID"), (730, "Truth"), (831, "Model"), (934, "Error")):
                _text(d, x, 95, label, 15, _GRAY)
            for a, state in enumerate(vis[i,t]):
                y = 132 + 40*a
                if a == j:
                    d.rectangle((684, y-18, 1006, y+19), "#dfefee")
                d.line((690, y-19, 1000, y-19), "#d4dfe5")
                _text(d, 690, y, _IDS[a], 17, _INK, True)
                _text(d, 730, y, _STATE[state])
                guess = states[i,t,a]
                _text(d, 831, y, _STATE[guess], 16, _RED if guess != state else _TEAL, True)
                value = f"{err[i,t,a]:.1f} px" if state == 0 and t else "—"
                _text(d, 1000, y, value, 16, _GRAY, anchor="rm")
            _timeline(d, err[i,:,j], vis[i,:,j], j, t)
            yield page


def _save_table(out, kinds, xy, vis, err, states):
    """Compare with a stationary click at the scene level so long tracks do not dominate."""
    with (out / "clips.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "motion", "surface_group", "visible", "mean_px640", "p95_px640",
                         "hold_mean_px640", "shown_within_2_5px640", "occluded", "occluded_shown",
                         "outside", "outside_shown"])
        for i, kind in enumerate(kinds):
            actual, shown = vis[i, 1:], states[i, 1:] == 0
            valid = actual == 0
            errors = err[i, 1:][valid]
            hold = np.linalg.norm(xy[i, 1:] - xy[i, :1], axis=-1)[valid]
            writer.writerow([i, kind, "standard" if i < 48 else "crosshatch", valid.sum(),
                             errors.mean(), np.percentile(errors, 95), hold.mean(),
                             (shown[valid] & (errors <= 2.5)).sum(), (actual == 1).sum(),
                             (shown & (actual == 1)).sum(), (actual == 2).sum(), (shown & (actual == 2)).sum()])


def save_test(data: Path, out: Path, xy_pred, vis_pred):
    """Export paired test examples and their full 15 Hz clips after model selection."""
    ffmpeg = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Set FFMPEG_BINARY to an FFmpeg build with libx264")
    xy_pred, vis_pred = np.asarray(xy_pred), np.asarray(vis_pred, dtype=int)
    if xy_pred.shape != (64, 48, 4, 2) or vis_pred.shape != (64, 48, 4):
        raise ValueError("Expected 64 clips, 48 frames and 4 anchors")
    xy, vis, kinds = [], [], []
    for i in range(64):
        with np.load(data / f"clip_{i:04}.npz") as clip:
            xy.append(clip["xy"])
            vis.append(clip["vis"])
            kinds.append(str(clip["kind"].item()))
    xy, vis = np.stack(xy).astype(float), np.stack(vis)
    err = np.linalg.norm(xy_pred - xy, axis=-1)
    cases = _examples(vis, err, 0, 48) + _examples(vis, err, 48, 64)
    args = data, cases, xy, vis, xy_pred, vis_pred, err
    out.mkdir(exist_ok=True, parents=True)
    _save_table(out, kinds, xy, vis, err, vis_pred)
    _plate(*args).save(out / "test.png")
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1024x512", "-r", "15", "-i", "-", "-an", "-c:v", "libx264",
           "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out / "test.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for page in _replay(*args):
            proc.stdin.write(page.tobytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
