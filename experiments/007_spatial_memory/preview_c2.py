"""Compare the four 007-C2 runs on matching simulated inputs."""

import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_MODELS = ("007-C", "A", "B", "C")
_LABELS = ("007-C    Baseline", "A    Shuffled", "B    Longer schedule", "C    Expanded scenes")
_COLORS = ("#465c76", "#00776a", "#bc570f", "#7546ab")
_SPLITS = ("test", "paired", "diverse")
_SPLIT_NAMES = ("Original", "Texture pair", "Diverse")
_STATES = ("Visible", "Occluded", "Outside")
_INK, _PAPER, _GRAY = "#142939", "#f6f8fa", "#50677b"
_TEAL, _RED = "#006f67", "#b02a37"
_RING, _CROSS = "#59fbe6", "#ffbf45"


def _validation(run):
    with (run / "history.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = []
    for row in rows:
        epoch = int(row["epoch"])
        record = json.loads((run / f"val_{epoch:02}.json").read_text(encoding="utf-8"))
        recall = [record["recall"][key] for key in ("visible", "occluded", "out_of_view")]
        records.append((epoch, row["val_mean_px224"], row["val_p95_px224"], *recall, row["val_score"]))
    if not records:
        raise ValueError(f"Empty validation history in {run}")
    values = np.array(records, dtype=float)
    values[:, 3:6] *= 100
    return values, int(np.argmin(values[:, -1]))


def save_curves(out: Path, runs: dict[str, Path]):
    """Plot each validation history through its last epoch, including the selected epoch."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    histories = [_validation(runs[key]) for key in _MODELS]
    last = int(max(history[:, 0].max() for history, _ in histories))
    fig = Figure(figsize=(13, 10), dpi=130, facecolor=_PAPER)
    FigureCanvasAgg(fig)
    fig.text(.04, .945, "Familiar   /   Validation during training", color=_INK, fontsize=19, weight="bold")
    fig.text(.962, .947, "007-C2     /     SIMULATION", color=_TEAL, ha="right", fontsize=11, weight="bold")
    styles = ("--", "-", "-.", "-")
    keys = [Line2D([], [], color=color, linestyle=style, lw=2.5)
            for color, style in zip(_COLORS, styles)]
    fig.legend(keys, _LABELS, bbox_to_anchor=(.035, .867, .93, .055), loc="center left",
               mode="expand", ncol=4, frameon=False, labelcolor=_INK, fontsize=11, borderaxespad=0)
    titles = ("Mean position error", "95th percentile position error", "Visible recall",
              "Occluded recall", "Outside-view recall", "Selected checkpoints")
    for k, title in enumerate(titles):
        x, y = .085 + .481*(k % 2), .66 - .273*(k // 2)
        ax = fig.add_axes([x, y, .386, .169], facecolor=_PAPER)
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=_INK, pad=11)
        if k == 5:
            ax.set_axis_off()
            columns = (.0, .274, .426, .56, .713, .855, 1.)
            header = ("Run", "Epoch", "Mean", "P95", "Vis.", "Occ.", "Out")
            for r, cells in enumerate([header] + [
                    (name, str(int(h[b, 0])), *(f"{v:.2f}" for v in h[b, 1:3]),
                     *(f"{v:.1f}" if np.isfinite(v) else "—" for v in h[b, 3:6]))
                    for name, (h, b) in zip(_MODELS, histories)]):
                level = .92 - .197*r
                for col, (at, text) in enumerate(zip(columns, cells)):
                    color = _GRAY if r == 0 else (_COLORS[r-1] if col == 0 else _INK)
                    ax.text(at, level, text, transform=ax.transAxes, va="center",
                            ha="left" if col == 0 else "right", fontsize=10, color=color,
                            weight="bold" if not r or not col else "normal")
                ax.plot([0, 1], [level-.097]*2, transform=ax.transAxes, color="#d0dae3", lw=.8)
            continue
        # Draw dashed lines over solid ones so overlaps remain discernible.
        for m in (3, 1, 2, 0):
            h, best = histories[m]
            color, style = _COLORS[m], styles[m]
            ax.plot(h[:, 0], h[:, k+1], color=color, linestyle=style, linewidth=1.9)
            ax.scatter(h[best, 0], h[best, k+1], s=54, color=color, edgecolors="white", zorder=4)
        ax.set_xlim(.3, last+.7)
        ax.set_xticks([1, *range(6, last+1, 6)] if last > 15 else range(1, last+1))
        ax.tick_params(length=0, labelsize=9, colors=_GRAY, pad=5)
        ax.set_xlabel("Epoch", fontsize=9, color=_GRAY, labelpad=4)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d0dae3", lw=.8)
        ax.set_axisbelow(True)
        if k < 2:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_ylim(bottom=0)
            ax.set_ylabel("px at 224", fontsize=9, color=_GRAY)
        elif k == 2 and all(np.nanmin(h[:, 3]) >= 90 for h, _ in histories):
            ax.set_yticks(np.arange(90, 101, 2))
            ax.set_ylim(89.5, 100.5)
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        else:
            ax.set_yticks(range(0, 101, 25))
            ax.set_ylim(-5, 105)
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.text(.04, .036, "Dots mark the earliest minimum validation score in each run.   "
             "Errors use the 224-pixel input scale.   Class recall is shown in percent.",
             color=_GRAY, fontsize=10)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "curves.png")


def _cases(xy, truth, coords, states):
    """Use equal model weights. Exclude clicks and score even suppressed predictions."""
    valid = truth == 0
    valid[:, :, 0] = False
    errors = np.linalg.norm(coords - xy[:, None], axis=-1).mean(axis=1)
    if not np.isfinite(errors[valid]).all():
        raise ValueError("Visible points require finite predictions from every run")

    def typical(values, mask):
        median = np.median(values[mask])
        flat = np.argmin(np.where(mask, abs(values - median), np.inf))
        return np.unravel_index(flat, mask.shape)

    aligned = valid[0] & valid[1] & (np.linalg.norm(xy[0] - xy[1], axis=-1) < .01)
    if not aligned.any() or not valid[2].any():
        raise ValueError("Need matched visible pairs and visible targets in the diverse split")
    pair = typical(errors[:2].mean(axis=0), aligned)
    diverse = typical(errors[2], valid[2])
    peak = np.unravel_index(np.argmax(np.where(valid, errors, -np.inf)), valid.shape)
    examples = [("Near-median matched view", 0, *pair), ("Same scene with new texture", 1, *pair),
                ("Near-median diverse view", 2, *diverse)]
    worst = ("Largest mean error", *peak)
    used = np.zeros(truth.shape[:2], bool)
    for _, split, i, _, _ in [*examples, worst]:
        used[split, i] = True

    # Sample from all qualifying point-frames with a fixed seed. Prefer unused clips.
    rng = np.random.default_rng(72)

    def event(*options):
        for title, mask in (*options, ("Visible sample", valid)):
            if mask.any():
                fresh = mask & ~used[:, :, None, None]
                pool = np.argwhere(fresh if fresh.any() else mask)
                s, i, t, j = pool[rng.integers(len(pool))]
                used[s, i] = True
                return title, s, i, t, j

    prev = np.roll(truth, 1, axis=2)
    false_hidden = valid & (states != 0).any(axis=1)
    false_visible = (truth != 0) & (states == 0).any(axis=1)
    false_visible[:, :, 0] = False
    examples.append(event(("False visible during occlusion", false_visible & (truth == 1)),
                          ("False visible outside the view", false_visible),
                          ("Occluded target", truth == 1)))
    examples.append(event(("False hidden on return", false_hidden & (prev != 0)),
                          ("False hidden", false_hidden),
                          ("First visible frame", valid & (prev != 0))))
    examples.append(worst)
    examples.append(event(("Outside the view", truth == 2)))
    examples.append(event(("Return to view", valid & (prev == 2))))
    return examples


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
    for r, width, color in ((10, 5, _INK), (8, 2, _RING)):
        for start in range(0, 360, 90) if hidden else (0,):
            d.arc((x-r, y-r, x+r, y+r), start, start + (63 if hidden else 360), color, width)


def _cross(d, x, y):
    for width, color in ((5, _INK), (3, _CROSS)):
        for sign in (-1, 1):
            d.line((x-5, y-5*sign, x+5, y+5*sign), color, width)


def _legend(d, x, y):
    _ring(d, x, y)
    _text(d, x+19, y, "Ground truth")
    _ring(d, x+151, y, True)
    _text(d, x+170, y, "Occluded projection")
    _cross(d, x+354, y)
    _text(d, x+372, y, "Prediction")


def _draw_predictions(page, origin, source, pos, truth, coords, states, query=False):
    """Show one shared anchor. Compact plates use one row, replays use a 2×2 grid."""
    small = source.width == 320
    scale = source.width / 640
    d = ImageDraw.Draw(page)
    for m, (guess, state) in enumerate(zip(coords, states)):
        x, y = origin
        if small:
            x += 336*m
        else:
            x += 656*(m % 2)
            y += 412*(m // 2)
        panel = source.copy()
        p = ImageDraw.Draw(panel)
        actual = truth != 2 and np.isfinite(pos).all()
        estimate = not query and (truth == 0 or state == 0) and np.isfinite(guess).all()
        if actual:
            a, b = np.rint((pos + .5)*scale - .5).astype(int).tolist()
        if estimate:
            u, v = np.rint((guess + .5)*scale - .5).astype(int).tolist()
            if actual and np.hypot(a-u, b-v) > 12:
                p.line((a, b, u, v), _INK, 4)
                p.line((a, b, u, v), _CROSS, 2)
        if actual:
            _ring(p, a, b, truth == 1)
        if estimate:
            _cross(p, u, v)
        page.paste(panel, (x, y))
        label_y = y+197 if small else y-23
        d.rectangle((x, label_y-8, x+4, label_y+9), _COLORS[m])
        _text(d, x+12, label_y, _MODELS[m] if small else _LABELS[m],
              16 if small else 19, _COLORS[m], True)
        color = _INK if query or state == truth else _RED
        _text(d, x+(145 if small else 458), label_y, "Query" if query else _STATES[state],
              16 if small else 19, color, True, "mm")
        dist = f"{np.linalg.norm(pos-guess):.1f} px" if truth == 0 and not query else "—"
        _text(d, x+panel.width, label_y, dist, 16 if small else 19, _INK, True, "rm")


def _load(data, split, index):
    return np.load(data / _SPLITS[split] / f"clip_{index:04}.npz")


def _plate(data, cases, xy, truth, coords, states):
    page = Image.new("RGB", (1376, 1672), _PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 34, "Familiar   /   Matched predictions", 30, _INK, True)
    _text(d, 1352, 34, "007-C2     /     SIMULATED TEST", 18, _TEAL, True, "rm")
    _legend(d, 36, 78)
    _text(d, 1352, 78, "Red indicates a visibility error. Distances use the original 640 × 360 frame.",
          17, _GRAY, anchor="rm")
    for m, label in enumerate(_LABELS):
        _text(d, 24+336*m, 121, label, 19, _COLORS[m], True)
    for row, (title, s, i, t, j) in enumerate(cases[:6]):
        y = 147+247*row
        d.line((24, y, 1352, y), "#c9d5df")
        _text(d, 24, y+18, title, 18, _INK, True)
        info = f"{_SPLIT_NAMES[s]}    /    Clip {i:04}    /    Frame {t:02}    /    Anchor {'ABCD'[j]}"
        _text(d, 688, y+18, info, 16, _GRAY, anchor="mm")
        _text(d, 1352, y+18, "Truth    " + _STATES[truth[s,i,t,j]], 17, _TEAL, True, "rm")
        with _load(data, s, i) as clip:
            image = Image.fromarray(clip["rgb"][t]).resize((320, 180), Image.Resampling.LANCZOS)
        _draw_predictions(page, (24, y+34), image, xy[s,i,t,j], truth[s,i,t,j],
                          coords[s,:,i,t,j], states[s,:,i,t,j])
    _text(d, 24, 1647, "All four runs contribute equally to the error ranking. A visible target keeps its "
          "predicted coordinate even if the model reports it hidden.", 16, _GRAY)
    return page


def _replay(data, cases, xy, truth, coords, states):
    for seq, (title, s, i, focus, j) in enumerate(cases, 1):
        with _load(data, s, i) as clip:
            rgb = clip["rgb"]
            kind = str(clip["kind"].item()).replace("_", " ").capitalize()
        header = f"{_SPLIT_NAMES[s]}    /    Clip {i:04}    /    {kind}"
        for t, frame in enumerate(rgb):
            page = Image.new("RGB", (1344, 976), _PAPER)
            d = ImageDraw.Draw(page)
            _text(d, 24, 28, header, 24, _INK, True)
            _text(d, 1320, 28, f"007-C2     /     SIMULATED TEST      {seq:02} of {len(cases):02}",
                  17, _TEAL, True, "rm")
            _text(d, 24, 64, f"Frame {t:02}    ·    Anchor {'ABCD'[j]}    ·    "
                  f"Truth    {_STATES[truth[s,i,t,j]]}", 19, _TEAL, True)
            _text(d, 1320, 64, f"Focus frame {focus:02}    /    {title}", 17,
                  _TEAL if focus == t else _GRAY, focus == t, "rm")
            d.line((24, 85, 1320, 85), "#c9d5df")
            _draw_predictions(page, (24, 135), Image.fromarray(frame), xy[s,i,t,j], truth[s,i,t,j],
                              coords[s,:,i,t,j], states[s,:,i,t,j], query=t == 0)
            d.rectangle((24, 914, 1319, 918), "#d1dce4")
            d.rectangle((24, 914, 23+27*(t+1), 918), _TEAL)
            x = 37+27*focus
            d.rectangle((x-2, 911, x+2, 921), _INK)
            _legend(d, 36, 946)
            _text(d, 1320, 946, "Red marks a visibility error.   Position error in original pixels    /    15 Hz",
                  16, _GRAY, anchor="rm")
            yield page


def save_test(out: Path, data: Path, predictions: dict[str, dict[str, tuple]]):
    """Compare frozen outputs only. Open RGB data lazily for the selected diagnostics."""
    ffmpeg = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Set FFMPEG_BINARY to an FFmpeg build with libx264")
    coords, states = (
        np.stack([[predictions[m][s][key] for m in _MODELS] for s in _SPLITS])
        for key in (0, 1)
    )
    if states.shape != (3, 4, 64, 48, 4) or coords.shape != states.shape+(2,):
        raise ValueError("Each run and split must have 64 clips, 48 frames and 4 anchors")
    if not np.isin(states, (0, 1, 2)).all():
        raise ValueError("Expected model classes 0, 1 or 2")
    states = states.astype(int)
    xy = np.empty((3, 64, 48, 4, 2))
    truth = np.empty(xy.shape[:-1], dtype=int)
    for s in range(3):
        for i in range(64):
            with _load(data, s, i) as clip:
                xy[s,i], truth[s,i] = clip["xy"], clip["vis"]
    cases = _cases(xy, truth, coords, states)
    args = data, cases, xy, truth, coords, states
    out.mkdir(parents=True, exist_ok=True)
    _plate(*args).save(out / "test.png")
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1344x976", "-r", "15", "-i", "-", "-an", "-c:v", "libx264",
           "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out / "test.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for page in _replay(*args):
            proc.stdin.write(page.tobytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
