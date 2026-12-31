"""007-H RGB replays. Only saved predictions and labels enter this display tool."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
FPS, SIZE = 15, (1344, 1080)
INK, MID, RULE, BG = "#122d43", "#516a7f", "#bfd0de", "#f4f7fa"
ROSE, GREEN = "#ac3352", "#066c60"
METHOD = dict(G2="Fixed origin + actions", G3="Fixed origin + agent", Multi="Five references",
              H1="Local updates", H2="Scene memory", H3="Scene + agent",
              H4="Long-term memory", H5i="Implicit motion", H5n="Neural projection")
PALETTE = dict(G2="#9c651f", G3="#d9750b", Multi="#7963cd", H1="#cd4271", H2="#694bc1",
               H3="#2764ca", H4="#00897c", H5i="#6652aa", H5n="#577418")
CORE = ("G3", "H1", "H3", "H4")
REMOVAL = ("Truth", "G3", "H4", "erase")
REMOVAL_STEP = 49
STARTS = ("A", "B", "C")
SPAWN_COLORS = ("#cd4271", "#2764ca", "#00897c")


def length(x):
    return np.linalg.norm(x, axis=-1)


def inside(x):
    return ((x >= 0) & (x <= [639, 359])).all(axis=-1)


@dataclass
class Clip:
    path: Path
    index: int
    kind: str
    surface: str
    pair: int
    truth: np.ndarray
    anchor: np.ndarray
    points: dict
    errors: dict

    def frames(self):
        with np.load(self.path) as archive:
            images = archive["rgb"]
        if images.shape != (len(self.truth), 360, 640, 3) or images.dtype != np.uint8:
            raise ValueError(f"Bad RGB sequence in {self.path}")
        return images

    def record(self, arm):
        err = self.errors[arm]
        return dict(split=self.path.parent.name, group=self.index, kind=self.kind,
                    surface=self.surface, pair=self.pair, frames=len(err),
                    out_of_frame_steps=int((~inside(self.anchor[1:])).sum()),
                    mean=float(err[1:].mean()), end=float(err[-1]), peak=float(err[1:].max()),
                    peak_frame=int(1+np.argmax(err[1:])))


def load_clips(data, out, split, arms):
    paths = sorted((data / split).glob("group_????.npz"))
    if not paths:
        raise ValueError(f"No scene archives in {data / split}")
    for path in paths:
        with np.load(path) as scene, np.load(out / "pred" / split / path.name) as tracks:
            xy, anchor = scene["xy"].astype(float), scene["anchor"].astype(float)
            if (xy.shape != anchor.shape or xy.shape[1:] != (2,) or len(xy) < 2 or
                    not np.isfinite([xy, anchor]).all() or int(scene.get("fps", FPS)) != FPS):
                raise ValueError(f"Invalid labels or frame rate in {path}")
            points = {arm: tracks[arm].astype(float) for arm in arms}
            points["Truth"] = xy
            for arm, a in points.items():
                if a.shape != xy.shape or not np.isfinite(a).all():
                    raise ValueError(f"Invalid predictions for {arm} in {path.name}")
            yield Clip(path, int(path.stem.split("_")[-1]), str(scene["kind"]),
                       str(scene["surface"]), int(scene.get("pair", -1)), xy, anchor,
                       points, {arm: length(a-xy) for arm, a in points.items()})


def middle(items, score):
    values = np.asarray([score(item) for item in items])
    return items[np.argmin(abs(values - np.median(values)))]


def spread(triple, arm):
    points = np.stack([c.points[arm][-1] for c in triple])
    return float(length(points-np.roll(points, 1, axis=0)).mean())


def choose_triple(clips, winner):
    pairs = defaultdict(list)
    for c in clips:
        if c.pair >= 0:
            pairs[c.pair].append(c)
    if not pairs or any(len(triple) != 3 for triple in pairs.values()):
        raise ValueError("Expected a complete matched triplet for each pair id")
    for triple in pairs.values():
        if any(len(c.truth) != len(triple[0].truth) or
               length(c.truth[-1]-triple[0].truth[-1]) > .005 for c in triple):
            raise ValueError(f"Different endpoints in triple {triple[0].pair}")
    return middle(list(pairs.values()), lambda triple: spread(triple, winner))


def choose(test, long, winner):
    def typical(items):
        return middle(items, lambda c: c.errors[winner][1:].mean())

    sections = []
    titles = {"exit": "The starting point leaves the frame",
              "hold": "The pet stops as the camera moves",
              "disturbed": "A nearby obstacle moves",
              "loop": "Returning to the starting view"}
    for kind, title in titles.items():
        subset = [c for c in test if c.kind == kind]
        if kind == "exit":
            subset = [c for c in subset if not inside(c.anchor).all()]
            if not subset:
                raise ValueError("No off-screen origin in the exit clips")
        if subset:
            sections.append((title, typical(subset)))
    eligible = [c for c in test if c.kind == "exit" and not inside(c.anchor[REMOVAL_STEP:]).all()]
    crossing = [c for c in eligible if inside(c.anchor[REMOVAL_STEP-1])]
    erased = middle(crossing or eligible, lambda c: c.errors["H4"][REMOVAL_STEP:].mean())
    loops = [c for c in long if c.kind == "loop"]
    shortest = min(len(c.truth) for c in loops)
    stress = typical([c for c in loops if len(c.truth) == shortest])
    worst = max(test, key=lambda c: c.errors[winner][1:].max())
    return sections, erased, stress, worst


@lru_cache(None)
def font(size, bold):
    for face in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, xy, msg, size=18, fill=INK, bold=False, anchor="lm"):
    draw.text(xy, msg, fill, font(size, bold), anchor)


def pixel(p):
    return tuple(np.rint(p).astype(int).tolist())


def stroked(draw, pts, color, width=2):
    draw.line(pts, INK, width+3, joint="curve")
    draw.line(pts, color, width, joint="curve")


def truth_marker(draw, p):
    x, y = pixel(p)
    for u, v in ((1, 0), (-1, 0), (0, 1)):
        stroked(draw, [((x+5*u), (y+5*v)), (x+15*u, y+15*v)], "white")


@lru_cache(None)
def sprite(color):
    """Every display sphere uses the same 12 px radius, independent of the prediction."""
    y, x = np.mgrid[-28:12, -20:21] / 12.
    shadow = .55 * np.exp(-1.7*(x-.12)**2-11*y*y)
    y += 1.
    r = np.hypot(x, y)
    z = np.sqrt(np.maximum(0., 1.-r*r))
    light = .44+.72*np.maximum(0., -.41*x-.60*y+.69*z)
    shine = 180*np.maximum(0., -.23*x-.37*y+.90*z)**40
    base = np.asarray(list(bytes.fromhex(color[1:])))
    rgba = np.zeros((*r.shape, 4))
    rgba[..., :3] = (base*light[..., None]+shine[..., None])*(r < 1.04)[..., None]
    rgba[..., 3] = 255*np.maximum(shadow, np.clip((1-r)*12+.5, 0, 1))
    return Image.fromarray(rgba.round().clip(0, 255).astype("uint8"))


def overlay(tile, clip, arm, color, t):
    d = ImageDraw.Draw(tile)
    p = clip.points[arm][t]
    if inside(clip.anchor[t]):
        x, y = pixel(clip.anchor[t])
        stroked(d, [(x, y-9), (x+9, y), (x, y+9), (x-9, y), (x, y-9)], "#ffe064")
    track = clip.points[arm][max(0, t-FPS):t+1]
    if len(track) > 1:
        stroked(d, [pixel(q) for q in track.clip(-2000, 2000)], color)
    if inside(p):
        x, y = pixel(p)
        orb = sprite(color)
        tile.paste(orb, (x-20, y-28), orb)
        d.ellipse((x-3, y-3, x+3, y+3), color, INK, 1)
    else:
        # A truncated arrow still indicates which way an off-screen estimate missed.
        v = p - [320, 180]
        end = [320, 180] + v/max(abs(v)/[314, 174])
        unit = v/length(v)
        perp = np.array([-unit[1], unit[0]])
        stroked(d, [pixel(end-15*unit-9*perp), pixel(end), pixel(end-15*unit+9*perp)], color, 4)
    truth_marker(d, clip.truth[t])


def heading(title, subtitle, series, out_of_frame=None):
    """The square-root axis keeps both small errors and off-frame misses visible."""
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    label(d, (24, 29), title, 28, bold=True)
    label(d, (24, 63), "Familiar    /    007-H    /    " + subtitle, 17, MID)
    d.line((24, 88, 1320, 88), RULE)
    label(d, (24, 916), "White ticks   True contact         Gold diamond   Starting point"
          "         Trails   Last second in image space", 17, MID)
    label(d, (1320, 916), "640 × 360 px     /     15 Hz", 17, MID, anchor="rm")
    d.line((24, 936, 1320, 936), RULE)
    label(d, (24, 959), "Error in pixels", 18, bold=True)
    label(d, (24, 983), "Square-root axis", 15, MID)
    if out_of_frame is not None and out_of_frame.any():
        d.rectangle((24, 1015, 38, 1029), "#f7d9de")
        label(d, (45, 1021), "Start outside", 15, ROSE)
    for i, (name, color, _) in enumerate(series):
        y = 960+i*28
        d.line((179, y, 204, y), color, 5)
        label(d, (214, y), name, 17, bold=True)
    left, right, top, bottom = 330, 1304, 952, 1042
    last = len(series[0][2])-1
    xs = np.linspace(left, right, last+1)
    if out_of_frame is not None:
        for t in np.flatnonzero(out_of_frame):
            d.rectangle((xs[t-1], top, xs[t], bottom), "#f7d9de")
    maximum = max(4, max(float(err.max()) for _, _, err in series))
    cap = int(np.ceil(maximum/4))*4
    for value in (0, cap//4, cap):
        y = bottom - (bottom-top)*np.sqrt(value/cap)
        d.line((left, y, right, y), RULE)
        label(d, (left-11, y), f"{value}", 15, MID, anchor="rm")
    for name, color, err in series:
        ys = bottom-(bottom-top)*np.sqrt(err/cap)
        d.line(list(zip(xs.tolist(), ys.tolist())), color, 3, joint="curve")
    for tick in np.linspace(0, last, 5):
        label(d, (left+(right-left)*tick/last, 1060), f"{round(tick/FPS, 2):g} s", 15, MID, anchor="mm")
    return image, xs


def clock(image, t, xs, title, detail, color=INK):
    d = ImageDraw.Draw(image)
    label(d, (928, 30), f"{t/FPS:.2f} s", 23, bold=True, anchor="rm")
    label(d, (928, 62), f"Step   {t} / {len(xs)-1}", 17, MID, anchor="rm")
    d.line((960, 22, 960, 68), RULE, 2)
    label(d, (993, 30), title, 21, color, True)
    label(d, (993, 62), detail, 17, MID)
    d.line((xs[t], 948, xs[t], 1045), "white", 6)
    d.line((xs[t], 948, xs[t], 1045), INK, 2)


def panel(page, index, tile, name, color, detail, status):
    x, y = 24+656*(index % 2), 134+402*(index//2)
    d = ImageDraw.Draw(page)
    d.rectangle((x, y-29, x+6, y-10), color)
    label(d, (x+15, y-20), name, 20, bold=True)
    label(d, (x+420, y-20), detail, 16, MID, anchor="rm")
    label(d, (x+638, y-20), status, 18, bold=True, anchor="rm")
    page.paste(tile, (x, y))


def prediction(page, index, frame, clip, arm, t, title, color):
    tile = Image.fromarray(frame)
    overlay(tile, clip, arm, color, t)
    prefix = "" if inside(clip.points[arm][t]) else "Outside    "
    panel(page, index, tile, title, color, f"Mean   {clip.errors[arm][1:].mean():.2f} px",
          f"{prefix}{clip.errors[arm][t]:.2f} px")


def comparison(clip, title, panels, only=None):
    header = f"{clip.path.parent.name.upper()} {clip.index:03}    /    {clip.kind}    /    {clip.surface}"
    colors = dict(PALETTE, Truth="#2abb88", erase="#7852c7")
    curves = [("Erased" if key == "erase" else key, colors[key], clip.errors[key])
              for key in panels if key != "Truth"]
    outside = ~inside(clip.anchor)
    layout, xs = heading(title, header.replace("_", " "), curves, outside)
    if panels == REMOVAL:
        x = xs[REMOVAL_STEP]
        d = ImageDraw.Draw(layout)
        for y in range(950, 1040, 8):
            d.line((x, y, x, y+4), colors["erase"], 3)
    frames = clip.frames()
    for t in range(len(xs)) if only is None else [only]:
        page = layout.copy()
        status = "Start outside frame" if outside[t] else "Start inside frame"
        detail = f"Start to true contact    {length(clip.anchor[t]-clip.truth[t]):.1f} px"
        if panels == REMOVAL:
            detail = f"Removal scheduled at step {REMOVAL_STEP}"
            if t >= REMOVAL_STEP:
                gap = length(clip.points["H4"][t]-clip.points["erase"][t])
                detail = f"Removed at {REMOVAL_STEP}    /    H4 gap   {gap:.2f} px"
        clock(page, t, xs, status, detail, ROSE if outside[t] else GREEN)
        for i, arm in enumerate(panels):
            if arm == "Truth":
                tile = Image.fromarray(frames[t])
                overlay(tile, clip, arm, colors[arm], t)
                panel(page, i, tile, "True contact", colors[arm], "", "Simulator")
                continue
            name = f"H4    Reference {'removed' if t >= REMOVAL_STEP else 'present'}" if arm == "erase" else (
                f"{arm}    {METHOD[arm]}")
            prediction(page, i, frames[t], clip, arm, t, name, colors[arm])
        yield page


def matched(triple, arm):
    series = [(s, color, c.errors[arm]) for s, color, c in zip(STARTS, SPAWN_COLORS, triple)]
    split = triple[0].path.parent.name.upper()
    subtitle = f"{split}   {' / '.join(str(c.index) for c in triple)}    /    {arm}    {METHOD[arm]}"
    title = "Three starts, one off-center destination" if split == "UNSEEN" else "Three starts, one destination"
    layout, xs = heading(title, subtitle, series)
    frames = [c.frames() for c in triple]
    truth = triple[0].truth[-1]
    ends = np.stack([c.points[arm][-1] for c in triple])
    gap = spread(triple, arm)
    # Display the final scene at a common magnification around the true endpoint.
    scale = min(10., 125/max(1., float(length(ends-truth).max())))
    x, y = truth
    endpoint = Image.fromarray(frames[0][-1]).transform(
        (640, 360), Image.Transform.AFFINE, (1/scale, 0, x-320/scale, 0, 1/scale, y-180/scale),
        resample=Image.Resampling.BICUBIC, fillcolor=INK)
    d = ImageDraw.Draw(endpoint)
    for offset, (s, color, _) in zip((ends-truth)*scale, series):
        X, Y = pixel(offset+[320, 180])
        stroked(d, [(320, 180), (X, Y)], color, 3)
        d.ellipse((X-5, Y-5, X+5, Y+5), color, "white", 1)
    truth_marker(d, (320, 180))
    d.rectangle((0, 313, 640, 360), INK)
    for i, (name, color, values) in enumerate(series):
        x = 32+208*i
        d.rectangle((x, 328, x+12, 340), color)
        label(d, (x+24, 334), f"{name}     {values[-1]:.2f} px", 18, "white", True)
    panel(layout, 3, endpoint, "Final positions", INK, "True endpoint at center", f"Scale   ×{scale:.1f}")
    for t in range(len(xs)):
        page = layout.copy()
        clock(page, t, xs, f"Final spread    {gap:.2f} px", "Mean gap between pairs of estimates")
        for i, (c, frame, (s, color, _)) in enumerate(zip(triple, frames, series)):
            prediction(page, i, frame[t], c, arm, t, f"Start {s}    /    {arm}", color)
        yield page


def encode(path, ffmpeg, sequences):
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "3",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    count = 0
    print("Encoding", path.name, flush=True)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for sequence in sequences:
            for page in sequence:
                process.stdin.write(page.tobytes())
                count += 1
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return count


def render(data, out, ffmpeg):
    winner = json.loads((out / "results.json").read_text(encoding="utf-8-sig"))["winner"]
    test = list(load_clips(data, out, "test", (*METHOD, "erase")))
    sections, erased, stress, worst = choose(test, list(load_clips(data, out, "long", METHOD)), winner)
    triples = [choose_triple(test, winner), choose_triple(load_clips(data, out, "unseen", [winner]), winner)]
    panels = CORE if winner in CORE else ("G3", winner, "H3", "H4")
    peak = worst.record(winner)
    image = next(comparison(worst, f"Largest {winner} error in the short test", panels, peak["peak_frame"]))
    image.save(out / "failure.png")
    counts = {}
    counts["comparison"] = encode(out / "comparison.mp4", ffmpeg,
                                  [comparison(c, title, CORE) for title, c in sections])
    counts["matched"] = encode(out / "matched.mp4", ffmpeg, [matched(triple, winner) for triple in triples])
    counts["erase"] = encode(out / "erase.mp4", ffmpeg,
                             [comparison(erased, "Clearing the starting reference", REMOVAL)])
    counts["stress"] = encode(out / "stress.mp4", ffmpeg,
                              [comparison(stress, "Long return to the starting view", panels)])
    info = dict(winner=winner, size=SIZE, fps=FPS, frames=counts, failure=peak, failure_panels=panels,
                comparison=[c.record(winner) for _, c in sections], comparison_panels=CORE,
                matched=[dict(spread=spread(triple, winner), clips=[c.record(winner) for c in triple])
                         for triple in triples],
                erase=dict(panels=REMOVAL, step=REMOVAL_STEP, H4=erased.record("H4"),
                           erase=erased.record("erase")), stress=stress.record(winner), stress_panels=panels,
                selection="Statistics describe the validation winner in native pixels after initialization. "
                          "Examples have mean errors nearest the median in each category. Exit requires an "
                          "off-screen starting point. Stress uses the shortest long loop category. "
                          "Match selection uses mean pairwise gaps between the three predicted endpoints. "
                          "Erasure uses the median H4 mean after step 48 among exits outside the frame "
                          "during that interval, preferring starts still visible at step 48. "
                          "Failure shows the largest error across the entire short test.",
                overlays="White ticks mark true contact. The yellow diamond marks the projected start when "
                         "in frame. The sphere's base marks the estimated contact. Overlays are display only.")
    (out / "examples.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print("Completed frames", counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data_h")
    cli.add_argument("--out", type=Path, default=ROOT / "memory_20261228")
    cli.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                     shutil.which("ffmpeg") or "ffmpeg")
    args = cli.parse_args()
    render(args.data, args.out, args.ffmpeg)
