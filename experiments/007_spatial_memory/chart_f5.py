"""Visualize the frozen 007-F5 motion probes from their archived pixel errors."""

import argparse
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INK, MUTED, RULE, PAPER = "#142d42", "#526b7d", "#c2d0dc", "#f4f7fa"
F1, F2, TEAL, ORACLE = "#8960c8", "#c46108", "#006c64", "#08668e"
W, H, Z = 1920, 1310, 2


@lru_cache(None)
def font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, Z * size)
        except OSError:
            pass
    return ImageFont.load_default(size=Z * size)


class Page:
    def __init__(self, height=H):
        self.image = Image.new("RGB", (W * Z, height * Z), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, message, size=22, color=INK, bold=False, align="lm"):
        self.draw.text((Z * x, Z * y), message, color, font(size, bold), align)

    def box(self, x1, y1, x2, y2, fill):
        self.draw.rectangle((Z * x1, Z * y1, Z * x2, Z * y2), fill)

    def line(self, points, color=RULE, width=2):
        self.draw.line([(Z * x, Z * y) for x, y in points], color, width * Z, joint="curve")

    def marker(self, x, y, arm):
        if arm == 0:
            self.box(x - 6, y - 6, x + 6, y + 6, F1)
        else:
            self.draw.ellipse(((x - 5) * Z, (y - 5) * Z, (x + 5) * Z, (y + 5) * Z),
                              F2, "white", Z)

    def section(self, left, y, number, title, description):
        self.text(left, y, f"F5.{number}", 25, TEAL, True)
        self.text(left + 85, y - 1, title, 31, bold=True)
        self.text(left, y + 48, description, 21, MUTED)

    def save(self, path):
        self.image.resize((W, self.image.height // Z), Image.Resampling.LANCZOS).save(path)


def read_trials(path):
    probes = {}
    expected = {"grid": (3, 3), "dist": (6,), "pixels": (3,), "path": (4,), "reset": (5, 160)}
    with np.load(path) as data:
        first = data["grid"].shape[:3]
        for name, shape in expected.items():
            a = data[name]
            if first[0] != 4 or a.shape != first + shape:
                raise ValueError(f"Unexpected {name} dimensions {a.shape}")
            if np.isinf(a).any() or (a < 0).any():
                raise ValueError(f"Invalid pixel error in {name}")
            means = np.nanmean(a, axis=(1, 2), dtype=np.float64)
            if not np.isfinite(means).all():
                raise ValueError(f"At least one condition in {name} has no valid results")
            probes[name] = means
    return first[1:], probes


def heatmaps(p, values):
    p.section(50, 200, 1, "Starting position",
              "Endpoint error after a 10 cm move from each of nine sites on the same desk.")
    low, high = values[:2].min(), values[:2].max()

    def color(t):
        return tuple(round(a + t * (b - a)) for a, b in
                     zip((228, 244, 241), (252, 173, 104)))

    for i, x in enumerate((136, 550)):
        p.text(x + 179, 307, ("F1    /    Integrated actions", "F2    /    Agent memory")[i],
               23, (F1, F2)[i], True, "mm")
        for j, label in enumerate(("Left", "Center", "Right")):
            p.text(x + 60 + 120 * j, 351, label, 19, MUTED, align="mm")
        for row, level in enumerate(("Far", "Middle", "Near")):
            y = 405 + row * 70
            if i == 0:
                p.text(50, y, level, 20, MUTED)
            for col, value in enumerate(values[i, row]):
                cx = x + 60 + 120 * col
                weight = (value - low) / max(high - low, 1e-8)
                p.box(cx - 58, y - 33, cx + 58, y + 33, color(weight))
                p.text(cx, y, f"{value:.2f}", 26, INK, True, "mm")
    p.text(50, 620, "Shared scale", 20, MUTED)
    p.text(285, 620, f"{low:.2f} px", 20, INK, True, "rm")
    for i in range(260):
        p.box(300 + i, 611, 301 + i, 630, color(i / 259))
    p.text(577, 620, f"{high:.2f} px", 20, INK, True)


def distances(p, metric, pixel):
    p.section(1008, 200, 2, "Distance from the anchor",
              "Hold the endpoint and direction fixed for each series. Both plots share a y-axis.")
    vmax = max(metric[:2].max(), pixel[:2].max(), .01)
    base = 10 ** math.floor(math.log10(vmax / 4))
    stride = next(base * n for n in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10) if base * n * 4 >= vmax)
    for k in range(5):
        y = 526 - 46 * k
        p.text(1050, y, f"{stride*k:g}", 19, MUTED, align="rm")
        for left, right in ((1070, 1485), (1570, 1844)):
            p.line([(left, y), (right, y)], width=1)
    for i in range(2):
        p.text(1030, 592 + i * 32, f"F{i + 1}", 19, (F1, F2)[i], True, "rm")
    groups = ((1070, 1485, "On the desk   /   cm", (5, 10, 15, 20, 30, 40), metric),
              (1570, 1844, "In the image   /   px", (50, 100, 150), pixel))
    for left, right, title, levels, matrix in groups:
        p.text((left + right) / 2, 301, title, 22, INK, True, "mm")
        xs = np.interp(levels, [levels[0], levels[-1]], [left, right])
        for x, level in zip(xs, levels):
            p.text(x, 556, str(level), 18, MUTED, align="mm")
        for i in (0, 1):
            points = list(zip(xs, 526 - 46 * matrix[i] / stride))
            p.line(points, (F1, F2)[i], (5, 3)[i])
            for (x, y), value in zip(points, matrix[i]):
                p.marker(x, y, i)
                p.text(x, 592 + i * 32, f"{value:.2f}", 19, (F1, F2)[i], True, "mm")


def paths(p, values):
    p.section(50, 730, 3, "Travel to the same endpoint",
              "Each route ends 10 cm from the same start after 210 steps. Longer routes add detours.")
    xs = (383, 541, 699, 857)
    p.text(66, 848, "Total travel", 21, MUTED, True)
    for i, x in enumerate(xs):
        p.text(x, 848, f"F{i+1}", 23, (F1, F2, MUTED, MUTED)[i], True, "mm")
    lines = [*values.T, values[:, -1] - values[:, 0]]
    for i, name in enumerate(("10 cm", "30 cm", "70 cm", "210 cm", "210 cm minus 10 cm")):
        y = 910 + 62 * i
        p.box(49, y - 29, 913, y + 29, "#e2efef" if i == 4 else "white")
        p.text(66, y, name, 20 if i == 4 else 22, INK, i == 4)
        for j, x in enumerate(xs):
            n = lines[i][j]
            value = f"{n:+.2f}" if i == 4 and abs(n) >= .005 else f"{abs(n):.2f}"
            p.text(x, y, value, 23, INK, j < 2, "mm")
    p.text(50, 1209, "Values are endpoint errors. A positive change means a larger error.", 20, MUTED)


def resets(p, errors):
    p.section(1008, 730, 4, "Resetting the anchor",
              "Move 40 cm out and back twice. Step 40 is the far end. Step 160 is the return home.")
    p.text(1023, 848, "Anchor source", 20, MUTED, True)
    p.text(1245, 848, "Trigger", 20, MUTED, True, "mm")
    cols = [(1387, "F2 · 40"), (1527, "F2 · 160"), (1667, "F2 · All"), (1810, "F1 · All")]
    for i, (x, label) in enumerate(cols):
        p.text(x, 848, label, 21, F2 if i < 3 else F1, True, "mm")
    for row, idx in enumerate((0, 1, 3, 2, 4)):
        y = 910 + 62 * row
        oracle = idx in (2, 4)
        p.box(1008, y - 29, 1870, y + 29, "#e4eff7" if oracle else "white")
        source = "True contact" if oracle else ("Prediction" if idx else "Initial click")
        p.text(1023, y, source, 21, ORACLE if oracle else INK, True)
        p.text(1245, y, ("None", "10 cm", "10 cm", "50 px", "50 px")[idx], 20, MUTED, align="mm")
        vals = (errors[1, idx, 39], errors[1, idx, 159], errors[1, idx].mean(), errors[0, idx].mean())
        for i, ((x, _), value) in enumerate(zip(cols, vals)):
            p.text(x, y, f"{value:.2f}", 23, INK, i == 2, "mm")
    p.text(1008, 1209, "Blue rows use simulator truth at resets. “All” averages the 160 steps.", 20, ORACLE)


def reset_curves(out, f2, scenes, directions):
    p = Page(1140)
    p.text(50, 52, "Familiar    /    Rebuilding the anchor during motion", 42, INK, True)
    p.text(1870, 53, "007-F5.4    /    F2 AGENT MEMORY", 23, TEAL, True, "rm")
    p.text(50, 111, f"{scenes} simulated desks    /    {directions} headings    /    Mean contact error in pixels", 23, MUTED)
    for x, label, color in ((1008, "Fixed anchor", INK), (1280, "Reset to estimate", F2),
                            (1570, "Reset to true contact", ORACLE)):
        p.line([(x, 112), (x + 43, 112)], color, 5)
        p.text(x + 56, 111, label, 21, color, True)
    p.line([(50, 157), (1870, 157)])
    ceiling = max(4, 4 * math.ceil(f2.max() / 4))
    x = np.linspace(118, 1826, 161)
    protocols = ((1, "Every 10 cm of travel", "The trigger uses total distance from executed commands, including return travel."),
                 (3, "At 50 px from the anchor", "A reset occurs when the predicted point moves 50 px from the last anchor."))
    for row, (index, title, explanation) in enumerate(protocols):
        base = 206 + row * 450
        p.text(50, base, title, 29, bold=True)
        p.text(1870, base, explanation, 21, MUTED, align="rm")
        top = base + 78
        for j in range(4):
            x0, x1 = x[40 * j], x[40 * (j + 1)]
            if j % 2 == 0:
                p.box(x0, top, x1, top + 261, "#e7eff5")
            p.text((x0 + x1) / 2, base + 48, "Return 40 cm" if j % 2 else "Move out 40 cm",
                   19, MUTED, True, "mm")
            p.line([(x1, top), (x1, top + 261)], width=2)
        def height(value):
            return top + 261 * (1 - value / ceiling)

        for k in range(5):
            tick = ceiling * k // 4
            y = height(tick)
            p.line([(x[0], y), (x[-1], y)], width=1)
            p.text(92, y, str(tick), 20, MUTED, align="rm")
        p.text(50, base + 369, "Step", 20, MUTED)
        for t in range(0, 161, 10):
            p.text(x[t], base + 369, str(t), 19, INK if t % 40 == 0 else MUTED, t % 40 == 0, "mm")
        for i, color in ((0, INK), (index, F2), (index + 1, ORACLE)):
            ys = height(np.r_[0., f2[i]])
            p.line(list(zip(x, ys)), color, 5 if i == 0 else 3)
            for t in (40, 80, 120, 160):
                cx, cy = x[t] * Z, ys[t] * Z
                p.draw.ellipse((cx - 6*Z, cy - 6*Z, cx + 6*Z, cy + 6*Z), color, "white", Z)
    p.line([(50, 1070), (1870, 1070)])
    p.text(50, 1103, "Each step is scored before resetting. The true-contact run uses the same reset times as "
           "the estimate but receives exact positions from the simulator.", 21, MUTED)
    p.save(out / "reset_curves.png")


def render(out):
    (scenes, directions), data = read_trials(out / "trials.npz")
    p = Page()
    p.text(50, 52, "Familiar    /    Anchor distance and motion history", 42, INK, True)
    p.text(1870, 53, "007-F5    /    FROZEN MODELS", 23, TEAL, True, "rm")
    p.text(50, 112, f"{scenes} simulated desks    /    {directions} headings    /    Mean contact error in pixels at 640 × 360", 23, MUTED)
    for i, (x, label) in enumerate(((1345, "F1   Integrated actions"), (1633, "F2   Agent memory"))):
        p.marker(x, 112, i)
        p.text(x + 17, 112, label, 21, INK, True)
    for y in (154, 675, 1249):
        p.line([(50, y), (1870, y)])
    for top, bottom in ((182, 648), (704, 1224)):
        p.line([(960, top), (960, bottom)])
    heatmaps(p, data["grid"])
    distances(p, data["dist"], data["pixels"])
    paths(p, data["path"])
    resets(p, data["reset"])
    p.text(50, 1279, "Lower error is better. Each camera stays fixed. Averages include only feasible trials.", 20, MUTED)
    p.text(1870, 1279, "F3   Body feedback      /      F4   Body feedback + mask", 20, MUTED, align="rm")
    p.save(out / "results.png")
    reset_curves(out, data["reset"][1], scenes, directions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
