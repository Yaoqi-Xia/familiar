"""Plot 007-G aggregate results and checkpoint traces from the four saved JSON files."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
W, H, Z = 1920, 1610, 2
INK, MUTED, RULE, PAPER = "#142d42", "#526b7d", "#c2d0dc", "#f4f7fa"
TEAL, RUST, BLUE = "#006c64", "#ae4d0a", "#08668e"
METHODS = dict(G0="Anchor only", G1="Initial projection", G2="Integrated actions",
               G3="Agent memory", G4="Fine-tuned memory", Multi="Multiple references")
PALETTE = dict(G0="#697b87", G1="#ca5867", G2="#8054c4", G3="#c46108", G4="#007f88", Multi="#3565c3")
PROBES = (("first_view", "Use initial projection features"),
          ("no_history", "Use current view instead of running mean"),
          ("swap_view_features", "Swap projection features between clips"),
          ("no_motion_memory", "Clear motion memory each step"),
          ("shuffle", "Shuffle the action sequence"),
          ("no_anchor_tracking", "Replace the additive anchor with the click"),
          ("oracle_anchor", "Substitute true anchor from simulator"))
SPECIAL = (("cancel", "Near cancellation"), ("aligned", "Move together"),
           ("opposite", "Move apart"), ("loop", "Double return"),
           ("hold", "Body stops"), ("ordinary", "Ordinary motion"))


@lru_cache(None)
def font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size * Z)
        except OSError:
            pass
    return ImageFont.load_default(size=size * Z)


class Page:
    def __init__(self):
        self.image = Image.new("RGB", (W * Z, H * Z), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, message, size=21, color=INK, bold=False, align="lm"):
        self.draw.text((x * Z, y * Z), message, color, font(size, bold), align)

    def line(self, points, color=RULE, width=2):
        self.draw.line([(x * Z, y * Z) for x, y in points], color, width * Z, joint="curve")

    def box(self, x0, y0, x1, y1, color):
        self.draw.rectangle((x0 * Z, y0 * Z, x1 * Z, y1 * Z), color)

    def mark(self, x, y, arm):
        color = PALETTE[arm]
        if arm == "G2":
            self.box(x-6, y-6, x+6, y+6, color)
        elif arm == "G4":
            self.draw.polygon([(Z*x, Z*(y-7)), (Z*(x+7), Z*(y+5)), (Z*(x-7), Z*(y+5))],
                              color, outline="white", width=Z)
        else:
            self.draw.ellipse(((x-6)*Z, (y-6)*Z, (x+6)*Z, (y+6)*Z), color, "white", Z)

    def method(self, y, arm):
        self.box(50, y-13, 57, y+13, PALETTE[arm])
        self.text(72, y, arm, 22, PALETTE[arm], True)
        self.text(158, y, METHODS[arm], 21)

    def save(self, path):
        self.image.resize((W, H), Image.Resampling.LANCZOS).save(path)


def overview(p, test, long):
    p.text(50, 52, "Familiar    /    Camera and body motion", 42, bold=True)
    p.text(1870, 53, "007-G    /    SIMULATION", 24, TEAL, True, "rm")
    p.text(50, 111, "Contact errors in native pixels at 640 × 360   /   Initial click excluded   /   "
           "Percentages report direction accuracy and the share within 5 px.", 23, MUTED)
    p.line([(50, 151), (1870, 151)])
    for x, name in ((710, "Test mean    /    96 steps"), (1362, "Joint motion D    /    96 steps"),
                    (1764, "D    /    450 steps")):
        p.text(x, 189, name, 23, INK, True, "mm")
    cols = [(452, "A   Still"), (614, "B   Camera"), (779, "C   Body"), (947, "D   Both"),
            (1118, "P95"), (1257, "Step error"), (1421, "Direction"), (1574, "Within 5 px"),
            (1764, "Long mean")]
    p.text(70, 230, "Method", 21, MUTED, True)
    for x, label in cols:
        p.text(x, 230, label, 20, MUTED, True, "mm")
    for i, arm in enumerate(METHODS):
        y = 273 + i * 47
        p.box(50, y-22, 1870, y+22, "white")
        p.box(864, y-22, 1029, y+22, "#e3f1ee")
        p.method(y, arm)
        item = test[arm]
        motion = item["D"]
        values = [item[letter]["mean"] for letter in "ABCD"]
        values += [motion["p95"], motion["step"], motion["angle45"], motion["within5"],
                   long[arm]["D"]["mean"]]
        for j, ((x, _), val) in enumerate(zip(cols, values)):
            number = f"{val:.1%}" if j in (6, 7) else f"{val:.2f}"
            p.text(x, y, number, 23, TEAL if j == 3 else INK, j in (3, 8), "mm")
    for x in (1030, 1661):
        p.line([(x, 171), (x, 531)])
    p.text(50, 563, "Direction counts steps within 45° of the true displacement on moves of at least 1 px. "
           "Step error compares predicted and true displacement between frames.", 20, MUTED)


def traces(p, logs):
    p.text(50, 637, "Validation mean error    /    D", 29, bold=True)
    p.text(50, 682, "G4 starts from G3 at update 2,000. Rings show checkpoints selected by score.", 21, MUTED)
    all_values = [row["val"]["mean"] for rows in logs.values() for row in rows]
    hi, lo = max(all_values), min(all_values)
    raw = max(hi - lo, .08) / 4
    unit = 10 ** math.floor(math.log10(raw))
    step = next(k * unit for k in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10) if k * unit >= raw)
    low = max(0, math.floor(lo/step) * step)
    n = max(4, math.ceil((hi-low)/step))
    left, right = 145, 891

    def at(x, y):
        return left+(right-left)*(x-500)/3500, 946-212*(y-low)/(n*step)

    for k in range(n+1):
        val = low + k*step
        y = at(500, val)[1]
        p.text(128, y, f"{val:.3f}".rstrip("0").rstrip("."), 18, MUTED, align="rm")
        p.line([(left, y), (right, y)], width=1)
    for tick in range(500, 4001, 500):
        x = at(tick, low)[0]
        p.text(x, 976, f"{tick:,}", 18, MUTED, align="mm")
    p.line([(at(2000, low)[0], 717), (at(2000, low)[0], 946)], RULE, 2)
    p.text((left+right)/2, 1009, "Optimizer updates", 19, MUTED, align="mm")
    for j, (arm, rows) in enumerate(logs.items()):
        color = PALETTE[arm]
        selected = min((r for r in rows if r["update"] > 2000), key=lambda r: r["val"]["score"])
        points = [at(r["update"], r["val"]["mean"]) for r in rows
                  if arm != "G4" or r["update"] >= 2000]
        p.line(points, color, (5, 4, 3)[j])
        for x, y in points:
            p.mark(x, y, arm)
        x, y = at(selected["update"], selected["val"]["mean"])
        radius = 10 + j*2
        p.draw.ellipse(((x-radius)*Z, (y-radius)*Z, (x+radius)*Z, (y+radius)*Z),
                       outline=color, width=2*Z)
        x = 75 + 297*j
        p.mark(x, 1055, arm)
        p.text(x+20, 1055, f"{arm}    {selected['val']['mean']:.2f} px    /    {selected['update']:,}",
               20, color, True)


def interventions(p, probes, full):
    p.text(1000, 637, "Interventions    /    G3", 29, bold=True)
    p.text(1000, 682, "Test D mean error. A positive change means worse accuracy.", 21, MUTED)
    p.text(1014, 735, "Input or state change", 20, MUTED, True)
    for x, label in ((1630, "Mean"), (1795, "Change")):
        p.text(x, 735, label, 20, MUTED, True, "mm")
    rows = [("full", "Unmodified G3")] + [(k, label) for k, label in PROBES if k in probes]
    pitch = 300 / len(rows)
    for idx, (key, label) in enumerate(rows):
        y = 756 + (idx + .5) * pitch
        oracle = key == "oracle_anchor"
        p.box(1000, y-pitch/2+1, 1870, y+pitch/2-1, "#e1edf6" if oracle else "white")
        p.text(1014, y, label, 21, BLUE if oracle else INK, idx == 0 or oracle)
        current = full if idx == 0 else probes[key]
        delta = current - full
        p.text(1630, y, f"{current:.2f}", 22, INK, idx == 0, "mm")
        label = f"{delta:+.3f}" if abs(delta) >= .0005 else "0.000"
        shade = RUST if delta >= .0005 else TEAL if delta <= -.0005 else MUTED
        p.text(1795, y, label if idx else "—", 22, shade, True, "mm")
    p.text(1000, 1081, "The blue row needs simulator truth and cannot be used on a real camera.", 19, BLUE)


def motion_types(p, test, counts):
    p.text(50, 1162, "Test mean error by motion    /    D", 29, bold=True)
    p.text(1870, 1162, "Bars use a common scale across all six conditions.", 21, MUTED, align="rm")
    vmax = max(.01, max(test[arm]["special"][k] for k, _ in SPECIAL for arm in METHODS))
    for j, (key, label) in enumerate(SPECIAL):
        note = f"  ({counts[key]})" if key in counts else ""
        p.text(495+j*248, 1214, label + note, 20, MUTED, True, "mm")
    for i, arm in enumerate(METHODS):
        y = 1257 + 47*i
        p.box(50, y-22, 1870, y+22, "white")
        p.method(y, arm)
        for j, (key, _) in enumerate(SPECIAL):
            value = test[arm]["special"][key]
            x = 495+j*248
            p.box(x-96, y-3, x+16, y+3, "#e6ecf1")
            if value > 0:
                p.box(x-96, y-3, x-96+112*value/vmax, y+3, PALETTE[arm])
            p.text(x+95, y, f"{value:.2f}", 21, INK, arm == "G3", "rm")
    p.text(50, 1571, "A    Static scene           B    Camera moves           C    Body moves           D    Both move", 21, MUTED)
    p.text(1870, 1571, "Lower error and higher percentages are better.", 21, MUTED, align="rm")


def render(out):
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    logs = {}
    for name in ("G2", "G3", "G4"):
        history = json.loads((out / (name + ".json")).read_text(encoding="utf-8"))
        logs[name] = [row for row in history if "val" in row]
        if [row["update"] for row in logs[name]] != list(range(500, 4001, 500)):
            raise ValueError(f"Missing validation results for {name}")
    p = Page()
    for y in (597, 1115, 1534):
        p.line([(50, y), (1870, y)])
    p.line([(960, 620), (960, 1090)])
    overview(p, results["test"], results["long"])
    traces(p, logs)
    interventions(p, results["interventions"]["G3"], results["test"]["G3"]["D"]["mean"])
    motion_types(p, results["test"], results.get("cases", {}).get("test", {}).get("special", {}))
    p.save(out / "results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "joint_20261227")
    render(parser.parse_args().out)
