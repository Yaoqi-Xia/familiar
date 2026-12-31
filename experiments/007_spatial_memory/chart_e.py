"""Build the 007-E test plate from scored summary rows, without loading clips or networks."""

import argparse
import csv
from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METHODS = ("Frozen C", "Tracker 004", "Template", "Learned", "Learned + motion")
SURFACES = ("wood", "low_texture", "solid", "dots", "plastic", "frosted", "stone", "stripes")
PALETTE = ("#f07567", "#b195df", "#eda641", "#7fcad0", "#519cff")
# The last column has no acceptance target.
METRICS = (("mean", "Mean", 5, 425), ("p50", "Median", 3, 598),
           ("p95", "P95", 15, 757), ("step", "Step error", 2, 955),
           ("coverage", "Shown", .99, 1160), ("hit5", "Shown within 5 px", None, 1626))
PAPER, INK, GRAY, RULE = "#f4f7fa", "#162e42", "#486175", "#c4d2de"
GOOD, BAD, AMBER = "#066f61", "#ab4131", "#92531c"


def _read(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["group"], row["arm"]
            if row["split"] != "test" or key[0] not in ("all", *SURFACES):
                continue
            if key[1] not in (("E0", "E1", "E2", "E3", "E4") if key[0] == "all" else ("E0", "E4")):
                continue
            if key in rows:
                raise ValueError(f"Duplicate test group and arm {key} in {path}")
            values = {name: float(row[name] or "nan") for name, *_ in METRICS}
            if not (0 <= values["hit5"] <= values["coverage"] <= 1):
                raise ValueError(f"Invalid coverage fractions for {key}")
            if key[1] != "E1" and not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"Missing test metric for {key}")
            rows[key] = values
    if len(rows) != 5+len(SURFACES)*2:
        raise ValueError("Need all five test arms and E0/E4 for all eight test materials")
    return rows


@lru_cache(None)
def _font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _label(draw, x, y, text, size=22, color=INK, bold=False, anchor="lm"):
    draw.text((round(x), round(y)), text, color, _font(size, bold), anchor)


def _number(value, rate=False):
    if not math.isfinite(value):
        return "—"
    return f"{100*value:.2f}%" if rate else f"{value:.2f}"


def _summary(d, rows):
    _label(d, 50, 52, "Familiar    /    Desk contact accuracy", 40, INK, True)
    _label(d, 1626, 52, "007-E    /    SIMULATED TEST", 23, GOOD, True, "rm")
    _label(d, 50, 106, "Visible desk targets    /    640 × 360 pixels    /    First frame excluded", 23, GRAY)
    _label(d, 1626, 106, "Green values meet individual targets before rounding.", 21, GOOD, True, "rm")
    d.line((50, 143, 1626, 143), RULE, 2)
    _label(d, 50, 175, "Tracking method", 23, INK, True)
    _label(d, 50, 210, "Proposed targets", 19, GRAY)
    for name, title, target, x in METRICS:
        _label(d, x, 175, title, 23, INK, True, "rm")
        goal = "All visible point-frames" if target is None else (
            f"> {target:.0%}" if name == "coverage" else f"< {target} px")
        _label(d, x, 210, goal, 19, GRAY, anchor="rm")
    for idx, desc in enumerate(METHODS):
        y = 264+60*idx
        arm = f"E{idx}"
        data = rows["all", arm]
        d.rectangle((40, y-29, 1640, y+28), "#fdf3e6" if idx == 1 else "#ffffff")
        d.rectangle((50, y-15, 57, y+15), PALETTE[idx])
        _label(d, 76, y, arm, 23, INK, True)
        _label(d, 127, y, desc, 22)
        for name, _, target, x in METRICS:
            value = data[name]
            if name == "hit5":
                d.rounded_rectangle((1225, y-6, 1498, y+6), 6, "#dfe7ed")
                if value > 0:
                    width = max(1, round(273*value))
                    d.rounded_rectangle((1225, y-6, 1225+width, y+6), min(6, width//2), PALETTE[idx])
            ok = target is not None and (value > target if name == "coverage" else value < target)
            _label(d, x, y, _number(value, name in ("coverage", "hit5")), 24,
                   GOOD if ok else INK, True, "rm")
    hidden = 1-rows["all", "E1"]["coverage"]
    _label(d, 50, 571, f"E1 hid {hidden:.2%} of points", 22, AMBER, True)
    _label(d, 324, 571, "Missing estimates are excluded from E1 errors. A missing or hidden point fails the 5 px check for every method.",
           21, GRAY)
    _label(d, 50, 611, "Step error measures the difference between predicted and true frame-to-frame motion. "
           "Shown measures the share of visible points displayed.", 20, GRAY)


def _materials(d, rows):
    delta = {m: rows[m, "E4"]["mean"]-rows[m, "E0"]["mean"] for m in SURFACES}
    wins = sum(v < 0 for v in delta.values())
    _label(d, 50, 702, "Effect of learned refinement by surface", 32, INK, True)
    _label(d, 1626, 702, f"E4 has lower mean error on {wins} of {len(delta)} surfaces", 22, INK, True, "rm")
    _label(d, 50, 758, "Surface", 22, INK, True)
    _label(d, 50, 793, "Test material", 18, GRAY)
    for title, first, second in (("Mean (px)", 335, 465), ("P95 (px)", 1160, 1290),
                                  ("Shown within 5 px", 1466, 1626)):
        _label(d, (first+second)/2-27, 758, title, 22, INK, True, "mm")
        _label(d, first, 793, "E0", 19, GRAY, True, "rm")
        _label(d, second, 793, "E4", 19, GRAY, True, "rm")
    center = 792
    _label(d, center, 758, "Mean change (E4 − E0, px)", 22, INK, True, "mm")
    _label(d, center-28, 793, "Lower error", 19, GOOD, True, "rm")
    _label(d, center, 793, "0", 18, GRAY, anchor="mm")
    _label(d, center+28, 793, "Higher error", 19, BAD, True)
    scale = 185/max(.1, max(map(abs, delta.values())))
    for idx, material in enumerate(sorted(delta, key=delta.get)):
        y = 849+54*idx
        if idx % 2 == 0:
            d.rectangle((40, y-27, 1640, y+27), "#ffffff")
        _label(d, 50, y, material.replace("_", " ").capitalize(), 22, INK, True)
        for arm, cols in (("E0", (335, 1160, 1466)), ("E4", (465, 1290, 1626))):
            data = rows[material, arm]
            for x, name in zip(cols, ("mean", "p95", "hit5")):
                _label(d, x, y, _number(data[name], name == "hit5"), 22,
                       INK if arm == "E4" else GRAY, arm == "E4", "rm")
        v = delta[material]
        end = center+int(round(scale*v))
        color = GOOD if v < 0 else BAD if v > 0 else GRAY
        if end != center:
            d.rectangle((min(center, end), y-7, max(center, end), y+7), color)
        tag = f"{v:+.2f}" if abs(v) >= .005 else "≈ 0"
        _label(d, end-10 if v < 0 else end+10, y, tag, 20, color, True, "rm" if v < 0 else "lm")
    d.line((center, 823, center, 1254), GRAY, 1)
    d.line((50, 1274, 1626, 1274), RULE, 2)
    _label(d, 50, 1312, "E0 and E4 use the same frozen tracker. E4 adds local matching and a motion loss. "
           "The E3 versus E4 comparison isolates the motion loss.", 20, GRAY)


def render(out):
    rows = _read(out / "summary.csv")
    page = Image.new("RGB", (1680, 1350), PAPER)
    draw = ImageDraw.Draw(page)
    _summary(draw, rows)
    _materials(draw, rows)
    page.save(out / "results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
