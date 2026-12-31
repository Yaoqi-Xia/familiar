"""007-H summary from saved scores and complete long-trial tracks."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
WIDTH, HEIGHT, SCALE = 1920, 1500, 2
INK, MID, RULE, BG = "#122d43", "#516a7f", "#c3d1dd", "#f4f7fa"
GREEN, PALE, BLUE = "#066c60", "#dbefeb", "#155e88"
METHOD = dict(G2="Fixed origin + actions", G3="Fixed origin + agent", Multi="Five references",
              H1="Local updates", H2="Scene memory", H3="Scene + agent",
              H4="Long-term memory", H5i="Implicit motion", H5n="Neural projection")
PALETTE = dict(G2="#9c651f", G3="#d9750b", Multi="#7963cd", H1="#cd4271", H2="#694bc1",
               H3="#2764ca", H4="#00897c", H5i="#6652aa", H5n="#577418")


@lru_cache(None)
def font(size, bold):
    for face in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(face, size*SCALE)
        except OSError:
            pass
    return ImageFont.load_default(size=size*SCALE)


class Figure:
    def __init__(self):
        self.page = Image.new("RGB", (WIDTH*SCALE, HEIGHT*SCALE), BG)
        self.pen = ImageDraw.Draw(self.page)

    def label(self, x, y, text, size=21, color=INK, bold=False, align="lm"):
        self.pen.text((SCALE*x, SCALE*y), text, color, font(size, bold), align)

    def box(self, x0, y0, x1, y1, color):
        self.pen.rectangle(tuple(v*SCALE for v in (x0, y0, x1, y1)), color)

    def line(self, xy, color=RULE, width=1):
        self.pen.line([(SCALE*x, SCALE*y) for x, y in xy], color, width*SCALE, joint="curve")

    def save(self, path):
        self.page.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(path)


def display(value, pct=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if pct else f"{value:.2f}"


def overview(fig, result):
    winner = result["winner"]
    fig.label(50, 58, "Familiar    /    Tracking beyond the starting point", 41, bold=True)
    fig.label(1870, 58, "007-H    /    SIMULATION", 25, GREEN, True, "rm")
    fig.label(50, 116, "Foot contact on a 640 × 360 image   /   Errors in pixels   /   Initial click excluded",
              23, MID)
    fig.label(1870, 116, f"Selected on validation    {winner}", 23, GREEN, True, "rm")
    fig.line([(50, 154), (1870, 154)], width=2)
    for x, msg in ((814, "Independent short test"), (1390, "Short test by condition"),
                   (1736, "Other tests")):
        fig.label(x, 192, msg, 23, bold=True, align="mm")
    fields = ("mean", "median", "p95", "step", "angle45", "within5", "exit", "far", "hold")
    names = ("Mean", "Median", "P95", "Step error", "Direction", "Within 5 px",
             "Start out", "Far", "Hold", "Long", "007-G")
    xs = (462, 590, 718, 850, 985, 1122, 1258, 1390, 1522, 1664, 1806)
    fig.label(69, 234, "Method", 21, MID, True)
    for x, name in zip(xs, names):
        fig.label(x, 234, name, 20, MID, True, "mm")
    for i, (arm, desc) in enumerate(METHOD.items()):
        y = 281+i*47+(9 if i >= 3 else 0)
        selected = arm == winner
        fig.box(50, y-22, 1870, y+22, PALE if selected else "white")
        fig.box(50, y-14, 57, y+14, PALETTE[arm])
        fig.label(73, y, arm, 22, PALETTE[arm], True)
        fig.label(158, y, desc, 21, INK, selected)
        values = [result["test"][arm][k] for k in fields]
        values += [result[key][arm]["mean"] for key in ("long", "reg")]
        for x, name, val in zip(xs, names, values):
            focus = name in ("Mean", "Start out")
            fig.label(x, y, display(val, name in ("Direction", "Within 5 px")), 22,
                      GREEN if focus else INK, focus or selected, "mm")
    for x in (397, 1190, 1592):
        fig.line([(x, 170), (x, 688)])
    fig.label(50, 723, "Start out    Projected starting point outside the image        "
              "Far    Contact at least 150 px from that point        Hold    Body stopped while the camera moves", 21, MID)
    fig.label(50, 763, "Long and 007-G report mean contact error. Step error measures displacement error. "
              "Higher direction accuracy and a larger share within 5 px are better.", 21, MID)
    fig.line([(50, 804), (1870, 804)], width=2)


def durations(data, out):
    trials = defaultdict(list)
    for path in sorted((data / "long").glob("group_????.npz")):
        with np.load(path) as scene, np.load(out / "pred" / "long" / path.name) as tracks:
            xy = scene["xy"][1:].astype(float)
            fps = int(scene.get("fps", 15))
            predictions = np.stack([tracks[arm][1:] for arm in METHOD])
            if fps != 15 or len(xy) % fps or predictions.shape[1:] != xy.shape:
                raise ValueError(f"Unexpected long-trial format in {path}")
            error = np.linalg.norm(predictions - xy, axis=-1)
            if not np.isfinite(error).all():
                raise ValueError(f"Nonfinite long-trial contact in {path}")
            trials[len(xy)//fps].append(error)
    if not trials:
        raise ValueError("No long trials found")
    return {k: np.stack(trials[k]) for k in sorted(trials)}


def curves(fig, trials, winner):
    duration = max(trials)
    data = trials[duration]
    fig.label(50, 855, "Contact error over time", 28, bold=True)
    fig.label(50, 901, f"{len(data)} clips of {duration} s each. Each point averages one 5 s interval.", 21, MID)
    arms = list(dict.fromkeys(["G3", "H1", "H3", "H4", winner]))
    idx = [list(METHOD).index(arm) for arm in arms]
    lines = data[:, idx].mean(0).reshape(len(arms), -1, 5*15).mean(2)
    maximum = max(4, lines.max())
    cap = int(np.ceil(maximum/4))*4
    left, right, top, bottom = 128, 1010, 1029, 1339
    # Same square-root y transform as the videos, to keep large misses legible.
    for fraction in (0., .0625, .25, .5625, 1.):
        value = cap*fraction
        y = bottom-(bottom-top)*np.sqrt(fraction)
        fig.label(left-18, y, f"{value:g}", 18, MID, align="rm")
        fig.line([(left, y), (right, y)])
    xs = left+(np.arange(lines.shape[1])+.5)*(right-left)/lines.shape[1]
    for i, (arm, ys) in enumerate(zip(arms, lines)):
        color = PALETTE[arm]
        x = 64+189*i
        fig.box(x, 958, x+30, 963, color)
        fig.label(x+44, 959, arm, 22, color, True)
        values = bottom-(bottom-top)*np.sqrt(ys/cap)
        fig.line(zip(xs, values), color, 4 if arm == winner else 3)
        for x, y in zip(xs, values):
            fig.box(x-3, y-3, x+3, y+3, color)
    for t in np.linspace(0, duration, 7):
        x = left+t*(right-left)/duration
        fig.line([(x, bottom), (x, bottom+8)], MID)
        fig.label(x, bottom+32, f"{t:g} s", 19, MID, align="mm")
    fig.label(50, 1442, "Square-root error axis. Curves include every step after the initial click.", 20, MID)


def by_duration(fig, trials, winner):
    fig.line([(1061, 840), (1061, 1453)], width=2)
    fig.label(1110, 855, "Mean error by clip duration", 28, bold=True)
    fig.label(1110, 901, "The three groups use different scenes and trajectories.", 21, MID)
    fig.label(1128, 960, "Model", 20, MID, True)
    xs = np.linspace(1355, 1765, len(trials))
    means = []
    for x, (duration, data) in zip(xs, trials.items()):
        fig.label(x, 960, f"{duration} s    ({len(data)})", 20, MID, True, "mm")
        means.append(data.mean((0, 2)))
    for i, arm in enumerate(METHOD):
        y = 1008+45*i
        selected = arm == winner
        fig.box(1110, y-21, 1870, y+21, PALE if selected else "white")
        fig.label(1128, y, arm, 22, PALETTE[arm], True)
        for x, vals in zip(xs, means):
            fig.label(x, y, display(vals[i]), 23, INK, selected, "mm")
    fig.label(1110, 1442, "Parentheses count clips. Lower errors indicate better placement.", 20, MID)


def render(data, out):
    report = json.loads((out / "results.json").read_text(encoding="utf-8-sig"))
    fig = Figure()
    overview(fig, report)
    long = durations(data, out)
    curves(fig, long, report["winner"])
    by_duration(fig, long, report["winner"])
    fig.save(out / "results.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data_h")
    cli.add_argument("--out", type=Path, default=ROOT / "memory_20261228")
    args = cli.parse_args()
    render(args.data, args.out)
