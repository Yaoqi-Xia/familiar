"""Make the 007-I summary from scored, frozen predictions."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parents[2] / "runs/007_spatial_memory/scale_20261228"
INK, MUTED, TEAL, BLUE = "#122d43", "#486779", "#007868", "#285caa"
LIGHT, GRID, WHITE = "#f0f5f7", "#d6e2e7", "#ffffff"
S = 2


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype("seguisb.ttf" if bold else "segoeui.ttf", size*S)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size*S)


def draw(out):
    report = json.loads((out / 'results.json').read_text())
    run = report['runs'][str(report['primary'])]
    main = run['test']['H3']
    virtual = main['I4']
    page = Image.new("RGB", (1500*S, 1050*S), LIGHT)
    pen = ImageDraw.Draw(page)

    def label(x, y, text, size=20, color=INK, bold=False, align="lm"):
        pen.text((S*x, S*y), text, color, font(size, bold), align)

    def box(x, y, w, h, color=WHITE):
        pen.rectangle((x*S, y*S, (x+w)*S, (y+h)*S), color)

    def panel(x, y, title, sub):
        box(x, y, 698, 380)
        label(x+27, y+41, title, 26, INK, True)
        label(x+27, y+80, sub, 18, MUTED)

    def bars(y, key, color, data, end, unit=''):
        label(65, y, key, 19, INK, True)
        for x, v in zip((295, 535), data):
            box(x, y-6, 116, 12, LIGHT)
            box(x, y-6, v/end*116, 12, color)
            label(x+184, y, f"{v:.2f}" + unit, 20, color, True, "rm")

    box(0, 0, 1500, 145, INK)
    label(40, 38, "FAMILIAR     /     007-I     /     FROZEN  H3", 19, "#82e8d4", True)
    label(40, 92, "A shared body length improves agreement across starts", 39, WHITE, True)
    label(1460, 40, "SIMULATION     •     640 × 360", 18, WHITE, True, "rm")
    panel(37, 170, "01    Original physical goal", "Mean error in pixels   /   I2 and I3 use simulator information")
    label(295, 295, "All steps", 18, MUTED, True)
    label(535, 295, "Origin outside", 18, MUTED, True)
    for i, (key, name) in enumerate([('I0', 'Frozen baseline'), ('I1', 'Unit conversion'),
                                     ('I2', 'True scale'), ('I3', 'True projection')]):
        bars(344 + i*53, key+'   '+name, BLUE if i<2 else MUTED,
             [main[key][k] for k in ('mean', 'exit')], 50)
    panel(765, 170, "02    One virtual goal, three starts", "Endpoint spread in pixels   /   Eight sets of identical RGB views")
    left = main['matched_controls']['reset']['groups']
    right = virtual['matched']['groups']
    ymax = 5 * (1 + int(max(g['spread'] for g in left+right) // 5))
    def yy(v):
        return 480 - 164*v/ymax
    for tick in (0, 3, ymax):
        y = yy(tick)
        box(830, y, 600, 1, GRID if tick != 3 else "#c77837")
        label(819, y, str(tick), 15, MUTED, False, 'rm')
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        x = 867 + i*75
        pen.line((x*S, yy(a['spread'])*S, x*S, yy(b['spread'])*S), GRID, width=6*S)
        for g, color in ((a, BLUE), (b, TEAL)):
            y = yy(g['spread'])
            pen.ellipse(((x-7)*S, (y-7)*S, (x+7)*S, (y+7)*S), color)
    label(793, 284, f"Size reset at birth    {main['matched_controls']['reset']['spread']:.2f}", 19, BLUE, True)
    label(1120, 284, f"Shared scale    {virtual['matched']['spread']:.2f}", 19, TEAL, True)
    label(793, 519, f"Goal under 3 px. Mean miss from the target remains {virtual['matched']['miss']:.2f} px.",
          18, MUTED)
    panel(37, 570, "03    Distance from the starting point", "I4 contact error on the desk   /   Both axes in body lengths")
    for tick in (0, .5, 1, 1.5):
        y = 876 - 125*tick
        box(113, y, 580, 1, GRID)
        label(100, y, f"{tick:g}", 16, MUTED, False, "rm")
    bins = virtual['by_net_distance_l']
    for i, (lo, name) in enumerate(zip((0, 1, 3, 6, 9), ('0–1', '1–3', '3–6', '6–9', '9+'))):
        x = 173 + i*115
        v = bins[str(lo)]['mean_l']
        box(x-30, 876-125*v, 60, 125*v, TEAL)
        label(x, 855-125*v, f"{v:.2f}", 20, TEAL, True, "mm")
        label(x, 909, name, 18, MUTED, True, "mm")
    panel(765, 570, "04    Size and position are separate checks", "I4 uses 24 px per length at the first view center")
    label(1275, 697, 'H3', 19, MUTED, True, 'rm')
    label(1426, 697, 'H4', 19, MUTED, True, 'rm')
    for j, (field, extract) in enumerate([
            ('Mean diameter error', lambda t, l: f"{t['size_mape']:.2%}"),
            ('Origin outside   /   mean error', lambda t, l: f"{t['exit_l']:.2f} L"),
            ('Within half a length during exits', lambda t, l: f"{t['exit_half']:.1%}"),
            ('Return after sleeping for 120 s', lambda t, l: f"{l['duration']['120']['sleep_end']:.2f} px")]):
        y = 742 + 51*j
        box(793, y-24, 632, 1, GRID)
        label(793, y, field)
        for a, x in zip(('H3', 'H4'), (1275, 1426)):
            label(x, y, extract(run['test'][a]['I4'], run['long'][a]['I4']), 20, INK, True, 'rm')
    label(38, 985, "256 short clips   /   24,576 steps   /   3,173 with the original contact outside the frame   /   Six 120 s sleep trials",
          19, INK, True)
    label(38, 1020, "I4 changes physical travel. Panels 02–04 use independent virtual targets. The original centimeter goals apply only to panel 01.",
          18, MUTED)
    page.resize((1500, 1050), Image.Resampling.LANCZOS).save(out / "results.png")


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=OUT)
    draw(cli.parse_args().out)
