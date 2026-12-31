"""Display frozen H3 results. Only saved labels, archived RGB and predictions are read."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
SIZE, FPS = (1360, 1080), 15
INK, RULE, PAPER, SECONDARY = "#0e1b2b", "#324357", "#f7f9fc", "#b6c5d6"
MINT, GOLD = "#55e1c4", "#ffdf77"
PANELS = (
    ("I0", "Frozen baseline", "I1 overlaps I0", "#87bcff"),
    ("I2", "True initial scale", "Simulator aid", "#ffc694"),
    ("I3", "True initial projection", "Simulator aid", "#cca8ff"),
    ("I4", "Virtual body length", "New target", MINT),
)
TITLES = {
    "exit": "The starting point leaves the camera view",
    "hold": "The pet stops while the camera keeps moving",
    "loop": "The camera and pet return to the start",
    "sleep": "The pet sleeps through a two-minute camera loop",
}


def norm(a):
    return np.linalg.norm(a, axis=-1)


def choose(data, out):
    """Select by H3 baseline performance among feasible virtual trajectories."""
    candidates = {kind: [] for kind in TITLES}
    for split, count in (("test", 256), ("long", 48)):
        for i in range(count):
            name = f"group_{i:04d}.npz"
            with np.load(data / split / name) as z:
                kind = str(z["kind"])
                if kind not in candidates or (split == "long" and
                                              (kind != "sleep" or len(z["xy"]) != 1801)):
                    continue
            with np.load(out / "clearance" / split / name) as audit:
                if not audit["safe"].all():
                    continue
            with np.load(out / "pred" / split / name) as z:
                error = norm(z["H3_I0"].astype(float) - z["truth"])[1:]
                score = float(error[-1] if kind == "sleep" else error.mean())
            candidates[kind].append((score, i, split))
    for kind, rows in candidates.items():
        median = float(np.median([r[0] for r in rows]))
        score, index, split = min(rows, key=lambda r: (round(abs(r[0] - median), 9), r[1]))
        yield dict(kind=kind, group=index, split=split, candidates=len(rows),
                   score=score, median=median, speed=10 if kind == "sleep" else 1)


@lru_cache(None)
def font(size, bold):
    names = ("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(d, x, y, value, size=17, color=PAPER, bold=False, anchor="lm"):
    d.text((x, y), value, color, font(size, bold), anchor)


def circle(d, p, radius, color, filled=False):
    x, y = p
    box = (x-radius, y-radius, x+radius, y+radius)
    d.ellipse(box, outline=INK, width=5)
    box = (x-radius+1, y-radius+1, x+radius-1, y+radius-1)
    d.ellipse(box, color if filled else None, color, width=2)


def line(d, points, color):
    d.line(points, INK, 5, joint="curve")
    d.line(points, color, 2, joint="curve")


def cross(d, p):
    x, y = p
    for u, v in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        line(d, [(x+4*u, y+4*v), (x+13*u, y+13*v)], PAPER)


def diamond(d, p):
    x, y = p
    line(d, [(x, y-9), (x+9, y), (x, y+9), (x-9, y), (x, y-9)], GOLD)


def mark(image, estimate, ref, color, diameters=None):
    d = ImageDraw.Draw(image)
    point, target = [tuple(map(round, p)) for p in (estimate, ref)]
    if diameters is not None:
        circle(d, target, round(diameters[1]/2), PAPER)
        circle(d, point, round(diameters[0]/2), color)
    if norm(estimate - ref) > 7:
        line(d, [point, target], color)
    circle(d, point, 6, color, True)
    cross(d, target)


def overlay(frame, p, q, anchor, color, diameters, zoom, corner):
    image = frame.copy()
    x, y = corner
    # Magnify the same source pixels around the midpoint, then redraw the marks.
    mid = (p + q) / 2
    cx, cy = 92, 60
    offset = mid + .5 - (np.array([cx, cy]) + .5)/zoom
    crop = frame.transform((184, 120), Image.Transform.AFFINE,
                           (1/zoom, 0, offset[0], 0, 1/zoom, offset[1]),
                           resample=Image.Resampling.BICUBIC, fillcolor=RULE)
    mark(crop, (p-mid)*zoom + [cx, cy], (q-mid)*zoom + [cx, cy], color,
         None if diameters is None else diameters*zoom)
    d = ImageDraw.Draw(image)
    diamond(d, tuple(map(round, anchor)))
    mark(image, p, q, color, diameters)
    d.rectangle((x-2, y-2, x+185, y+121), PAPER)
    image.paste(crop, (x, y))
    d.rectangle((x, y, x+35, y+22), INK)
    text(d, x+18, y+10, f"{zoom}×", 14, bold=True, anchor="mm")
    return image


def inset_location(points):
    """Prefer the corner furthest from all displayed paths through the clip."""
    def clearance(corner):
        d = np.maximum(np.abs(points - corner - [92, 60]) - [92, 60], 0)
        return np.min(norm(d))
    return max([(12, 12), (444, 12), (12, 228), (444, 228)], key=clearance)


def panel_xy(i):
    return 28 + (i % 2)*664, 151 + (i//2)*456


def template(clip, errors, ceiling):
    page = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(page)
    caption = f"FAMILIAR    /    007-I    /    H3     •     {clip['split'].upper()}   {clip['group']:03d}"
    text(d, 28, 26, caption, 17, MINT, True)
    text(d, 28, 65, TITLES[clip["kind"]], 33, bold=True)
    d.line((28, 98, 1332, 98), RULE)
    for i, (key, title, note, color) in enumerate(PANELS):
        x, y = panel_xy(i)
        d.rounded_rectangle((x, y-39, x+42, y-9), radius=6, fill=color)
        text(d, x+21, y-25, key, 18, INK, True, "mm")
        text(d, x+55, y-26, title, 22, bold=True)
        if key == "I4" and clip["kind"] == "sleep":
            note = "Same target"
        text(d, x+335, y-25, note, 17, color)
        left, right = x+43, x+486
        values = errors[key]
        text(d, x, y+373, str(ceiling), 14, SECONDARY)
        text(d, x, y+395, "0", 14, SECONDARY)
        d.line((left, y+373, right, y+373), RULE)
        d.line((left, y+395, right, y+395), RULE)
        xs = np.linspace(left, right, len(values)).tolist()
        ys = (y+395-22*values/ceiling).tolist()
        d.line(list(zip(xs, ys)), color, 2)
        text(d, x+640, y+384, f"Mean   {values[1:].mean():.1f} px", 17, SECONDARY, anchor="rm")
    d.line((28, 1024, 1332, 1024), RULE)
    circle(d, (36, 1050), 7, PANELS[0][-1], True)
    text(d, 52, 1050, "Estimate")
    cross(d, (177, 1050))
    text(d, 201, 1050, "Target")
    diamond(d, (306, 1050))
    text(d, 325, 1050, "Start")
    travel = "All targets coincide." if clip["kind"] == "sleep" else "I4 changes travel distance."
    text(d, 432, 1050, travel + " Rings show local body size in I4.", 17, MINT)
    text(d, 1332, 1050, "Contact error   /   640 × 360 px", 16, SECONDARY, anchor="rm")
    return page


def frames(data, out, clip):
    name = f"group_{clip['group']:04d}.npz"
    with np.load(data / clip["split"] / name) as z:
        images, anchor = z["rgb"], z["anchor"]
        if images.shape != (len(anchor), 360, 640, 3) or int(z["fps"]) != FPS:
            raise ValueError(f"Unexpected RGB data in {name}")
    with np.load(out / "pred" / clip["split"] / name) as z:
        pred = {k: z["H3_" + k].astype(float) for k, *_ in PANELS}
        if not np.all(norm(z["H3_I1"] - pred["I0"]) < .005):
            raise ValueError(f"I1 differs from I0 in {name}")
        target = {k: z["virtual" if k == "I4" else "truth"].astype(float) for k in pred}
        sizes = np.column_stack((z["H3_size"], z["virtual_size"]))
        outside = z["outside"].astype(bool)
    n = len(images)-1
    points = [*pred.values(), *target.values()]
    if (any(p.shape != (n+1, 2) or not np.isfinite(p).all() for p in points) or
            sizes.shape != (n+1, 2) or not np.isfinite(sizes).all() or (sizes <= 0).any() or
            outside.shape != (n+1,)):
        raise ValueError(f"Invalid scale replay in {name}")
    errors = {k: norm(pred[k]-target[k]) for k in pred}
    clip["mean_px"] = {k: float(v[1:].mean()) for k, v in errors.items()}
    clip["end_px"] = {k: float(v[-1]) for k, v in errors.items()}
    ceiling = max(5, 5*int(np.ceil(max(err.max() for err in errors.values())/5)))
    # Keep both size rings fully visible. All four insets use the same zoom.
    bounds = np.abs(pred["I4"] - target["I4"]) + sizes.max(axis=1, keepdims=True)
    zoom = max(1, min(6, 100//ceiling, int(np.min([170, 110]/bounds))))
    corner = inset_location(np.vstack([*points, anchor]))
    base = template(clip, errors, ceiling)
    for t in range(0, n+1, clip["speed"]):
        page = base.copy()
        d = ImageDraw.Draw(page)
        text(d, 1332, 26, f"{t/FPS:.2f} s   /   {n/FPS:.2f} s      •      {clip['speed']}× speed",
             18, SECONDARY, True, "rm")
        text(d, 1332, 65, "Start outside frame" if outside[t] else "Start inside frame",
             22, GOLD if outside[t] else PAPER, True, "rm")
        frame = Image.fromarray(images[t])
        for i, (k, _, _, color) in enumerate(PANELS):
            x, y = panel_xy(i)
            text(d, x+640, y-26, f"{errors[k][t]:.1f} px", 22, color, True, "rm")
            tile = overlay(frame, pred[k][t], target[k][t], anchor[t], color,
                           sizes[t] if k == "I4" else None, zoom, corner)
            page.paste(tile, (x, y))
            at = x+43+443*t/n
            d.line((at, y+367, at, y+401), PAPER, 2)
        yield t, page


def render(data, out, ffmpeg):
    cases = list(choose(data, out))
    video = out / "comparison.mp4"
    cmd = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "3",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for clip in cases:
            print("Rendering", clip, flush=True)
            clip["first_video_frame"] = count
            for t, image in frames(data, out, clip):
                if clip["kind"] == "exit" and t == 96:
                    image.save(out / "comparison.png")
                process.stdin.write(image.tobytes())
                count += 1
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)
    meta = dict(size=SIZE, frames=count, fps=FPS, cases=cases, poster="Last frame of the exit clip",
                selection="Include only virtual targets passing every frame of the clearance audit. "
                          "Choose H3 I0 mean post-click error nearest each eligible test category median. "
                          "For 120 s sleep use the nearest median endpoint error. "
                          "Choose the lower group ID on ties within rounding to nine decimals.",
                reference="I0, I2 and I3 use the original target. I4 follows its own virtual target. "
                          "The colored and white rings indicate estimated and true local equivalent "
                          "diameters in pixels. Diameters are visual guides. Charts use all frames.")
    (out / "examples.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    print("Video frames", count, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data_h")
    cli.add_argument("--out", type=Path, default=ROOT / "scale_20261228")
    cli.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                     shutil.which("ffmpeg") or "ffmpeg")
    args = cli.parse_args()
    render(args.data, args.out, args.ffmpeg)
