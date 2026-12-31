"""Summarize the archived 007-F training logs and aggregate results."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ARMS = ("F0", "F1", "F2", "F3", "F4")
NAMES = ("Fixed click", "Integrated actions", "Agent memory", "Body feedback", "Body + mask")
HUES = ("#de665b", "#9467c9", "#d27a13", "#009199", "#386dd9")
PAPER, INK, GRAY, RULE = "#f4f7fa", "#142d42", "#526b7d", "#c3d2de"
TEAL, RUST = "#096759", "#9b421e"
UPDATES = tuple(range(500, 4001, 500))
PROBES = (("no_agent", "Reset Agent Token"), ("no_slots", "Reset memory slots"),
          ("no_history", "Reset dynamic state"), ("shuffle", "Shuffle action order"),
          ("swap_rgb", "Swap desk RGB"), ("no_body", "Remove body feedback"),
          ("no_mask", "Remove body mask"))


def _metric(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid pixel error {value}")
    return float(value)


def _history(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    checkpoints = [row for row in rows if "val" in row]
    if tuple(row["update"] for row in checkpoints) != UPDATES:
        raise ValueError(f"Expected eight validation measurements in {path}")
    return [_metric(row["val"]["mean"]) for row in checkpoints]


@lru_cache(None)
def _font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _label(d, x, y, message, size=21, color=INK, bold=False, anchor="lm"):
    d.text((x, y), message, color, _font(size, bold), anchor)


def _table(d, results):
    _label(d, 50, 50, "Familiar    /    Moving a logical body", 41, INK, True)
    _label(d, 1750, 50, "007-F    /    SIMULATED DESK", 23, TEAL, True, "rm")
    _label(d, 50, 104, "Contact error in pixels    /    640 × 360    /    Initial click excluded", 23, GRAY)
    _label(d, 1750, 104, "Camera pose stays constant within each clip.", 22, GRAY, anchor="rm")
    d.line((50, 141, 1750, 141), RULE, 2)
    _label(d, 50, 177, "Method", 24, INK, True)
    _label(d, 50, 215, "Lower error is better", 19, GRAY)
    columns = [
        ("test", "mean", "Mean", 494), ("test", "median", "Median", 643),
        ("test", "p95", "P95", 783), ("test", "step", "Step error", 938),
        ("test", "fixed", "Fixed", 1140), ("test", "varied", "Varied", 1300),
        ("long", "mean", "Mean", 1554), ("long", "p95", "P95", 1733)]
    for x, text in ((675, "Test    /    96 steps"), (1164, "Test mean by camera pose"),
                    (1562, "Long clips    /    450 steps")):
        _label(d, x, 177, text, 23, INK, True, "mm")
    for _, _, title, x in columns:
        _label(d, x, 215, title, 20, GRAY, anchor="rm")
    for i, arm in enumerate(ARMS):
        y = 267+58*i
        d.rectangle((42, y-28, 1758, y+28), "white")
        d.rectangle((50, y-14, 57, y+14), HUES[i])
        _label(d, 76, y, arm, 24, INK, True)
        _label(d, 133, y, NAMES[i], 22)
        for split, key, _, x in columns:
            value = _metric(results[split][arm][key])
            _label(d, x, y, f"{value:.2f}", 24, INK, key == "mean", "rm")
    for x in (979, 1349):
        d.line((x, 162, x, 527), RULE, 2)
    d.line((50, 555, 1750, 555), RULE, 2)


def _curves(d, histories):
    _label(d, 50, 599, "Validation mean error", 30, INK, True)
    _label(d, 50, 645, "Each point evaluates 96 steps. Training sequences grow in three stages.", 20, GRAY)
    xs = [123+102*i for i in range(8)]
    for start, end, text, hue in ((0, 1, "16 steps", "#e0ebf1"), (1, 3, "48 steps", "#d1e4eb"),
                                  (3, 7, "96 steps", "#bddde2")):
        d.rectangle((xs[start], 682, xs[end], 717), hue)
        _label(d, (xs[start]+xs[end])/2, 698, text, 18, INK, True, "mm")
    values = [v for series in histories.values() for v in series]
    low, high = min(values), max(values)
    # Keep equally spaced grid lines and a little room for the outer markers.
    unit = 10 ** math.floor(math.log10(max(high-low, .1)/4))
    step = next(k*unit for k in (1, 2, 2.5, 5, 10) if 4*k*unit >= high-low)
    origin = math.floor(low/step)*step
    lines = max(1, math.ceil((high-origin)/step))
    bottom, height = 1010, 262
    for i in range(lines+1):
        y = bottom-i*height/lines
        _label(d, 102, y, f"{origin+step*i:g}", 18, GRAY, anchor="rm")
        d.line((xs[0], y, xs[-1], y), RULE, 1)
    for i, x in enumerate(xs):
        if i in (1, 3):
            d.line((x, 717, x, bottom), RULE, 2)
        _label(d, x, 1040, f"{UPDATES[i]:,}", 18, GRAY, anchor="mm")
    _label(d, 480, 1076, "Optimizer updates", 19, GRAY, anchor="mm")
    _label(d, 50, 1137, "Last point", 20, GRAY)
    for i, arm in enumerate(ARMS[1:], 1):
        series = histories[arm]
        points = [(x, bottom-(v-origin)*height/(step*lines)) for x, v in zip(xs, series)]
        d.line(points, HUES[i], 4, joint="curve")
        for x, y in points:
            d.ellipse((x-6, y-6, x+6, y+6), HUES[i], "white", 2)
        x = 183+(i-1)*174
        d.rectangle((x, 1124, x+7, 1150), HUES[i])
        _label(d, x+16, 1137, f"{arm}   {series[-1]:.2f} px", 20, INK, True)


def _probes(d, results):
    _label(d, 946, 599, "Effect of each intervention", 30, INK, True)
    _label(d, 946, 645, "Change in test mean error from the same model. Positive values are worse.", 20, GRAY)
    _label(d, 946, 699, "Intervention", 21, GRAY, True)
    changes = {}
    arms = ARMS[1:] if "F1" in results["interventions"] else ARMS[2:]
    width = 552 // len(arms)
    centers = [1183 + width*(i+.5) for i in range(len(arms))]
    for i, arm in enumerate(arms):
        _label(d, centers[i], 699, arm, 22, INK, True, "mm")
        for key, _ in PROBES:
            if arm == "F1" and key not in ("shuffle", "swap_rgb"):
                continue
            if (key == "no_body" and arm == "F2") or (key == "no_mask" and arm != "F4"):
                continue
            actual = _metric(results["interventions"][arm][key])
            changes[i, key] = actual - results["test"][arm]["mean"]
    scale = max(.01, max(abs(v) for v in changes.values()))
    for row, (key, title) in enumerate(PROBES):
        y = 753+55*row
        _label(d, 946, y, title, 21)
        for i, x in enumerate(centers):
            delta = changes.get((i, key))
            if delta is None:
                _label(d, x, y, "—", 21, GRAY, anchor="mm")
                continue
            negative = delta < 0
            rgb = (132, 212, 192) if negative else (253, 168, 111)
            weight = math.sqrt(abs(delta)/scale)
            bg = tuple(round(255-(255-v)*weight) for v in rgb)
            d.rectangle((x-width/2+2, y-26, x+width/2-2, y+26), bg)
            if abs(delta) < .005:
                label, color = "0.00", INK
            else:
                label, color = f"{delta:+.2f}", TEAL if negative else RUST
            _label(d, x, y, label, 22, color, True, "mm")
    _label(d, 946, 1137, "A dash means the intervention does not apply to that model.", 19, GRAY)


def render(out):
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    histories = {arm: _history(out / f"{arm}.json") for arm in ARMS[1:]}
    page = Image.new("RGB", (1800, 1250), PAPER)
    draw = ImageDraw.Draw(page)
    _table(draw, results)
    _curves(draw, histories)
    draw.line((900, 581, 900, 1159), RULE, 2)
    _probes(draw, results)
    draw.line((50, 1181, 1750, 1181), RULE, 2)
    _label(draw, 50, 1213, "The test uses checkpoints chosen on validation data. "
           "The last validation point can differ from the selected checkpoint.", 19, GRAY)
    _label(draw, 1750, 1213, "Removing body feedback also removes the F4 mask.", 19, GRAY, anchor="rm")
    page.save(out / "results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    render(parser.parse_args().out)
