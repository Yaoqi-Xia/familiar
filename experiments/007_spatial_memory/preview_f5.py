"""Compare F2 reset policies from archived F5.4 contacts. No model inference."""

import argparse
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
FPS, SIZE = 15, (1600, 900)
PAPER, INK, GRAY, RULE = "#f4f7fa", "#142d42", "#526b7d", "#c3d2de"
ACCENTS = ("#2068bf", "#cc5708", "#7b4caa")
BALLS = ("#51acff", "#ff9f45", "#cc9aff")
NAMES = ("Fixed anchor", "Predicted anchor", "True anchor")
NOTES = ("One click at the start", "Reset from F2 every 10 cm", "Simulator only   /   Oracle every 10 cm")


@lru_cache(None)
def font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, x, y, value, size=20, color=INK, bold=False, align="lm"):
    draw.text((x, y), value, font=font(size, bold), anchor=align, fill=color)


@dataclass
class Clip:
    scene: int
    direction: int
    truth: np.ndarray
    points: np.ndarray
    events: np.ndarray
    title: str

    @property
    def errors(self):
        return np.linalg.norm(self.points-self.truth, axis=-1)

    def active(self, method, step):
        # The incoming prediction is scored before this step can change the anchor.
        switches = np.flatnonzero(self.events[method, :step])
        last = switches[-1] if switches.size else 0
        pos = self.points[method, last] if method == 1 else self.truth[last]
        return pos, len(switches)


def select(archive):
    with np.load(archive) as data:
        truth = data["truth"].astype(float)
        pred = data["pred"][1, :, :, :3].astype(float)
        events = data["events"][1, :, :, :3].astype(bool)
    s, d, n, _ = truth.shape
    if n != 161 or pred.shape != (s, d, 3, 161, 2) or events.shape != pred.shape[:-1]:
        raise ValueError("Unexpected F5.4 archive shape")
    keep = np.isfinite(truth).all((-1, -2))
    indices = np.argwhere(keep)
    if len(indices) < 2 or not np.isfinite(pred[keep]).all():
        raise ValueError("Insufficient valid paths or a missing prediction on a valid path")
    xy, est, change = truth[keep], pred[keep], events[keep]
    if not np.allclose(xy[:, None, 0], est[:, :, 0], atol=.001):
        raise ValueError("Missing shared initial click")
    if change[:, 0].any() or not np.array_equal(change[:, 1], change[:, 2]):
        raise ValueError("Inconsistent matched reset events")
    error = np.linalg.norm(est-xy[:, None], axis=-1)
    average = error[:, 0, 1:].mean(1)
    first = np.argmin(abs(average-np.median(average)))
    extra = error[:, 1, -1]-error[:, 0, -1]
    candidates = np.flatnonzero(indices[:, 0] != indices[first, 0])
    if not candidates.size:
        raise ValueError("Need paths from at least two different scenes")
    q95 = np.percentile(extra, 95)
    second = candidates[np.argmin(abs(extra[candidates]-q95))]
    clips = [Clip(int(indices[i, 0]), int(indices[i, 1]), xy[i], est[i], change[i], title)
             for i, title in ((first, "Median fixed-anchor error"),
                              (second, "High return error after self-reset"))]
    return clips, dict(paths=len(indices), median_fixed_mean=float(np.median(average)),
                       p95_extra_end=float(q95))


def diamond(d, x, y, color):
    coords = [(x-10, y), (x, y-10), (x+10, y), (x, y+10), (x-10, y)]
    d.line(coords, INK, width=6, joint="curve")
    d.line(coords, color, width=3, joint="curve")


def cross(d, x, y):
    for dx, dy in ((1, 0), (0, 1)):
        line = (x-10*dx, y-10*dy, x+10*dx, y+10*dy)
        d.line(line, INK, width=6)
        d.line(line, "white", width=3)


def crop(image, clip):
    # All methods share the same display crop, fixed throughout the replay.
    points = np.vstack([clip.truth, clip.points.reshape(-1, 2)]).clip([0, 0], [639, 359])
    lo, hi = points.min(0), points.max(0)
    scale = min(1., max(.35, *((hi-lo+[60, 72])/[640, 360])))
    size = np.array([640., 360.])*scale
    origin = ((lo+hi-size)/2-[0., 9.]).clip([0., 0.], [640., 360.]-size)
    tile = image.resize((512, 288), Image.Resampling.LANCZOS, box=(*origin, *np.minimum(origin+size, [640, 360])))

    def at(q):
        return tuple(np.rint((q-origin+.5) * .8/scale-.5).astype(int).tolist())

    return tile, at


def tile_at(tile, at, clip, method, step):
    image = tile.copy()
    draw = ImageDraw.Draw(image)
    color = BALLS[method]
    trace = [at(q) for q in clip.points[method, :step+1]]
    if len(trace) > 1:
        draw.line(trace, INK, 5)
        draw.line(trace, color, 3)
    origin, _ = clip.active(method, step)
    diamond(draw, *at(origin), "#ffdf75")
    x, y = trace[-1]
    # A stylized sphere sits above the predicted contact. Size is illustrative.
    draw.ellipse((x-12, y-24, x+12, y), fill=color, outline=INK, width=2)
    draw.ellipse((x-6, y-20, x-1, y-15), fill="white")
    draw.ellipse((x-4, y-4, x+4, y+4), fill=color, outline=INK, width=2)
    cross(draw, *at(clip.truth[step]))
    return image


def frames(data, clip, section):
    with np.load(data / f"scene_{clip.scene:04d}.npz") as scene:
        tile, at = crop(Image.fromarray(scene["rgb"]), clip)
    base = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(base)
    label(d, 24, 33, "Familiar     /     F2 anchor resets", 33, INK, True)
    label(d, 1576, 33, "007-F5.4     /     FROZEN MODEL     /     SIMULATION", 21, GRAY, True, "rm")
    label(d, 24, 84, f"{section:02d}     {clip.title}", 23, INK, True)
    label(d, 584, 84, f"Scene {clip.scene:03d}   /   Direction {clip.direction}", 19, GRAY)
    d.line((24, 115, 1576, 115), RULE)
    err = clip.errors
    for method in range(3):
        x = 24 + method*520
        d.rounded_rectangle((x, 136, x+6, 189), 3, ACCENTS[method])
        label(d, x+18, 146, NAMES[method], 24, INK, True)
        label(d, x+18, 180, NOTES[method], 18, GRAY)
        label(d, x+492, 180, "Current error", 16, GRAY, False, "rm")
    diamond(d, 38, 562, "#ffdf75")
    label(d, 60, 562, "Active anchor", 19, GRAY)
    cross(d, 236, 562)
    label(d, 256, 562, "True contact", 19, GRAY)
    label(d, 1576, 562, "Each reset takes effect on the following step. True anchors require simulator labels.",
          19, GRAY, False, "rm")
    d.line((24, 595, 1576, 595), RULE)
    label(d, 24, 628, "Contact error", 22, INK, True)
    label(d, 24, 660, "640 × 360 pixels", 18, GRAY)
    label(d, 24, 701, "Clip means", 18, GRAY, True)
    for method, name in enumerate(("Fixed", "Predicted", "True")):
        y = 737+36*method
        d.line((24, y, 50, y), ACCENTS[method], width=4)
        label(d, 60, y, name, 19)
        label(d, 249, y, f"{err[method, 1:].mean():.2f} px", 19, INK, True, "rm")
    limit = max(4, int(2*np.ceil(err.max()/2)))

    def pixel(t, e):
        return (348+round(1200*int(t)/160), 818-round(188*float(e)/limit))

    for v in (0, limit//2, limit):
        _, y = pixel(0, v)
        d.line((348, y, 1548, y), RULE)
        label(d, 335, y, str(v), 16, GRAY, False, "rm")
    for t in np.flatnonzero(clip.events[1]):
        x, _ = pixel(t, 0)
        d.line((x, 630, x, 818), "#d6dfe8", 1)
    for t in (0, 40, 80, 120, 160):
        x, _ = pixel(t, 0)
        label(d, x, 844, f"{t}", 17, GRAY, False, "mm")
    label(d, 948, 876, "Action steps    /    15 Hz    /    Vertical lines show reset times", 17, GRAY, False, "mm")
    for method in (2, 0, 1):
        d.line([pixel(t, v) for t, v in enumerate(err[method])], ACCENTS[method], 3, joint="curve")
    for t in range(161):
        page = base.copy()
        draw = ImageDraw.Draw(page)
        leg = max(0, t-1) // 40
        state = ("Outbound", "Returning")[leg % 2] if t else "Initial click"
        label(draw, 943, 84, f"Trip {1+leg//2}    /    {state}", 20, INK, True)
        label(draw, 1576, 84, f"Step {t:3d} / 160     •     {t/FPS:.2f} s", 20, GRAY, False, "rm")
        x, _ = pixel(t, 0)
        draw.line((x, 623, x, 822), INK, 2)
        for method in range(3):
            panel = 24+520*method
            page.paste(tile_at(tile, at, clip, method, t), (panel, 204))
            label(draw, panel+492, 146, f"{err[method, t]:.2f} px", 25, ACCENTS[method], True, "rm")
            pos, resets = clip.active(method, t)
            label(draw, panel+2, 514, f"Anchor   ({pos[0]:.1f}, {pos[1]:.1f})", 18, GRAY)
            status = f"Resets   {resets}" if method else "Initial click"
            label(draw, panel+492, 514, status, 18, ACCENTS[method], True, "rm")
            _, y = pixel(t, err[method, t])
            draw.ellipse((x-5, y-5, x+5, y+5), fill=ACCENTS[method], outline="white", width=2)
        yield page


def render(data, out, ffmpeg):
    clips, summary = select(out / "reset.npz")
    summary.update(fps=FPS, methods=["fixed", "self10", "oracle10"],
                   selection="Nearest median fixed mean and nearest P95 self minus fixed terminal error "
                             "from a different scene. Scene and direction IDs are zero based.",
                   markers="Active anchors are shown before each scored step. Display spheres have a fixed radius.",
                   examples=[])
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "17", "-preset", "veryfast", "-threads", "3", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out / "reset.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as movie:
        for i, clip in enumerate(clips, 1):
            summary["examples"].append(dict(scene=clip.scene, direction=clip.direction,
                                            means=clip.errors[:, 1:].mean(1).tolist(),
                                            ends=clip.errors[:, -1].tolist(),
                                            resets=np.flatnonzero(clip.events[1]).tolist()))
            for image in frames(data, clip, i):
                movie.stdin.write(image.tobytes())
        image.save(out / "reset.png")
    if movie.returncode:
        raise subprocess.CalledProcessError(movie.returncode, command)
    (out / "reset_examples.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data_f5")
    parser.add_argument("--out", type=Path, default=ROOT / "anchor_20261227")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                        shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()
    render(args.data, args.out, args.ffmpeg)
