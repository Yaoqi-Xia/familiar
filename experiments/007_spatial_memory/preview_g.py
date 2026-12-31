"""Render the matched 007-G clips from saved pixel tracks, without model inference."""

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
PAGE = (1344, 1080)
FPS = 15
INK, MUTED, PAPER, RULE = "#142d42", "#526b7d", "#f5f8fb", "#c3d2de"
CAMERA, BODY = "#27acdd", "#e99d24"
TITLES = dict(Truth="Simulator", G0="Reference anchor", G1="Initial projection",
              G2="Integrated actions", G3="Agent memory", G4="Fine-tuned memory",
              Multi="Multiple references")
COLORS = dict(Truth="#2db990", G0=CAMERA, G1="#e16e76", G2="#8963d7", G3=BODY,
              G4="#17a5b5", Multi="#397ad1")
TOPICS = dict(cancel="Motion nearly cancels", aligned="Camera follows the body",
              opposite="Camera and body move apart", hold="Body stops, camera continues",
              loop="Camera and body return")
COMPARISON = ("Truth", "G2", "G3", "G4")
STRESS = ("Truth", "G1", "G3", "Multi")
FAILURE = ("Truth", "G2", "G3", "Multi")


def norm(x):
    return np.linalg.norm(x, axis=-1)


@dataclass
class Clip:
    path: Path
    index: int
    kind: str
    camera: str
    surface: str
    special: str
    actions: np.ndarray
    xy: np.ndarray
    points: dict
    errors: dict

    def images(self):
        with np.load(self.path) as group:
            images = group["rgb"]
        if images.shape != (len(self.actions)+1, 360, 640, 3) or images.dtype != np.uint8:
            raise ValueError(f"Expected 640 x 360 RGB frames in {self.path}")
        return images

    @property
    def mean(self):
        return float(self.errors["G3"][1:].mean())

    @property
    def anchor_error(self):
        return norm(self.points["G0"] - self.xy[1])

    @property
    def relative_error(self):
        return norm((self.points["G3"] - self.points["G0"]) - (self.xy[3] - self.xy[1]))

    def record(self):
        return dict(split=self.path.parent.name, group=self.index, camera=self.camera,
                    kind=self.kind, surface=self.surface, special=self.special, frames=len(self.xy[0]),
                    G3_mean=self.mean, G3_peak=float(self.errors["G3"][1:].max()),
                    G3_peak_frame=1+int(np.argmax(self.errors["G3"][1:])),
                    anchor_mean=float(self.anchor_error[1:].mean()),
                    offset_mean=float(self.relative_error[1:].mean()))


def clips(data, out, split):
    with np.load(out / (split + ".npz")) as archive:
        models = {arm: archive[arm] for arm in TITLES if arm != "Truth"}
    n = len(models["G3"])
    if not n or any(len(m) != n for m in models.values()):
        raise ValueError(f"Missing groups in {split} prediction archive")
    for i in range(n):
        path = data / split / f"group_{i:04d}.npz"
        # Load labels only until we know which videos to render.
        with np.load(path) as group:
            truth = group["xy"].astype(float)
            actions = group["actions"]
            if truth.shape != (4, len(actions)+1, 2) or not np.isfinite(truth).all():
                raise ValueError(f"Invalid A/B/C/D contact labels in {path}")
            if not np.allclose(truth[:, 0], truth[0, 0], atol=.001):
                raise ValueError(f"Initial clicks differ in {path}")
            points = {"Truth": truth[3]}
            for key, archived in models.items():
                if archived[i].shape != truth.shape or not np.isfinite(archived[i, 3]).all():
                    raise ValueError(f"Invalid {key} tracks in {path}")
                points[key] = archived[i, 3].astype(float)
            errors = {key: norm(value-truth[3]) for key, value in points.items()}
            yield Clip(path, i, str(group["kind"]), str(group["camera"]), str(group["surface"]),
                       str(group["special"]) if "special" in group else "ordinary",
                       actions, truth, points, errors)


def typical(candidates):
    values = np.array([c.mean for c in candidates])
    return candidates[np.argmin(abs(values-np.median(values)))]


def choose(test, long):
    comparison = [(title, typical(group)) for tag, title in TOPICS.items()
                  if (group := [c for c in test if c.special == tag])]
    if not comparison:
        comparison.append(("Joint motion", typical(test)))
    details = [(title, c) for title, c in comparison if c.special in ("cancel", "opposite", "hold")]
    joint = [c for c in long if norm(c.actions).max() > 0 and norm(c.xy[1]-c.xy[0]).max() >= 1.]
    stress = [("Thirty seconds of joint motion", typical(joint or long))]
    failure = max(test, key=lambda c: c.errors["G3"][1:].max())
    return comparison, details or comparison, stress, failure


@lru_cache(None)
def font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(d, x, y, msg, size=18, color=INK, bold=False, anchor="lm"):
    d.text((x, y), msg, anchor=anchor, font=font(size, bold), fill=color)


def point(p):
    return tuple(np.rint(p).astype(int).tolist())


def segment(d, coords, color, width=3):
    d.line(coords, INK, width=width+3, joint="curve")
    d.line(coords, color, width=width, joint="curve")


def diamond(d, pos):
    x, y = point(pos)
    segment(d, [(x, y-9), (x+9, y), (x, y+9), (x-9, y), (x, y-9)], CAMERA)


def start(d, pos):
    x, y = point(pos)
    d.ellipse((x-5, y-5, x+5, y+5), "white", INK, 2)


def contact(d, pos):
    x, y = point(pos)
    for dx, dy in ((1, 0), (-1, 0), (0, 1)):
        segment(d, (x+5*dx, y+5*dy, x+13*dx, y+13*dy), "white", 2)


def ball(tile, pos, color):
    """The fixed-radius overlay uses the same foot convention for every method."""
    x, y = pos
    if not (0 <= x < 640 and 0 <= y < 360):
        return
    x0, x1 = max(0, int(x)-20), min(640, int(x)+21)
    y0, y1 = max(0, int(y)-26), min(360, int(y)+10)
    rect = (x0, y0, x1, y1)
    image = np.asarray(tile.crop(rect)).astype(float)
    v, u = np.mgrid[y0:y1, x0:x1]
    u, v = (u-x)/12., (v-y)/12.
    image *= (1-.45*np.exp(-2*(u-.16)**2-12*v*v))[..., None]
    v += 1
    radius = np.hypot(u, v)
    z = np.sqrt(np.maximum(0, 1-radius**2))
    lighting = np.maximum(0, -.4*u-.65*v+.63*z)
    highlight = np.maximum(0, -.22*u-.37*v+.9*z)**40
    alpha = np.clip((1-radius)*12+.5, 0, 1)[..., None]
    hue = np.array(list(bytes.fromhex(color[1:])))
    paint = (.43+.72*lighting[..., None])*hue + 170*highlight[..., None]
    image = (1-alpha)*image + alpha*paint
    tile.paste(Image.fromarray(image.round().clip(0, 255).astype("uint8")), rect)
    draw = ImageDraw.Draw(tile)
    u, v = point(pos)
    draw.ellipse((u-3, v-3, u+3, v+3), color, INK, 1)


def chart(d, series, last):
    """All curves use the same pixel scale within a section."""
    top, bottom, left, right = 952, 1032, 288, 1320
    cap = max(5, 5*int(np.ceil(max(float(v.max()) for _, _, v in series)/5)))
    d.line((24, top-16, right, top-16), RULE)
    text(d, 24, top+2, "Error in pixels", 18, bold=True)
    for i, (label, color, values) in enumerate(series):
        y = top+30+24*i
        d.line((24, y, 50, y), color, width=5)
        text(d, 62, y, label, 16, bold=True)
    for value in (0, cap):
        y = bottom-(bottom-top)*value/cap
        d.line((left, y, right, y), RULE)
        text(d, left-12, y, str(value), 16, MUTED, anchor="rm")
    for t in np.linspace(0, last, 5):
        x = left+(right-left)*t/last
        text(d, x, 1054, f"{t/FPS:g} s", 15, MUTED, anchor="mm")
    for _, color, values in series:
        points = [(left+(right-left)*t/last, bottom-(bottom-top)*value/cap)
                  for t, value in enumerate(values)]
        d.line(points, color, width=3, joint="curve")


def header(clip, title, arms):
    layout = Image.new("RGB", PAGE, PAPER)
    d = ImageDraw.Draw(layout)
    caption = f"Familiar    /    007-G    /    {clip.path.parent.name.upper()} {clip.index:03}"
    caption += f"    /    {clip.camera.replace('_', ' ')}    /    {clip.kind.replace('_', ' ')}    /    {clip.surface.replace('_', ' ')}"
    text(d, 24, 30, title, 27, bold=True)
    text(d, 24, 64, caption, 17, MUTED)
    d.line((24, 89, 1320, 89), RULE)
    if arms:
        series = [(arm, COLORS[arm], clip.errors[arm]) for arm in arms[1:]]
        text(d, 24, 914, "White ticks mark true contact. Colored trails show the last second in image space.", 17, MUTED)
    else:
        series = [("Anchor", CAMERA, clip.anchor_error), ("Body offset", BODY, clip.relative_error),
                  ("Joint / G3", COLORS["G4"], clip.errors["G3"])]
        text(d, 24, 914, "White dot   Initial click      /      Blue diamond   Reference anchor      /      Gold line   Body offset", 17, MUTED)
    text(d, 1320, 914, "640 × 360 px    /    15 Hz", 17, MUTED, anchor="rm")
    chart(d, series, len(clip.actions))
    return layout


def clock(d, clip, t):
    last = len(clip.actions)
    text(d, 915, 30, f"{t/FPS:.2f} s", 22, bold=True, anchor="rm")
    text(d, 915, 63, f"Step   {t} / {last}", 17, MUTED, anchor="rm")
    x, y = 980, 45
    u, v = clip.actions[t-1] if t else (0., 0.)
    d.ellipse((x-29, y-29, x+29, y+29), "white", RULE, 2)
    d.line((x-24, y, x+24, y), RULE)
    d.line((x, y-24, x, y+24), RULE)
    target = (x+23*u, y-23*v)
    d.line([(x, y), target], INK, 3)
    u1, v1 = target
    d.ellipse((u1-4, v1-4, u1+4, v1+4), INK)
    text(d, 1030, 30, "Executed motion   /   cm per step", 17, bold=True)
    status = f"X  {u:+.2f}      Y  {v:+.2f}" if u or v else "Stopped" if t else "Initial click"
    text(d, 1030, 63, status, 17, MUTED)
    x = 288+1032*t/last
    d.line((x, 949, x, 1035), "white", 6)
    d.line((x, 949, x, 1035), INK, 2)


def panel(image, slot, tile, title, color, caption, status):
    x, top = 24+656*(slot % 2), 134+402*(slot // 2)
    d = ImageDraw.Draw(image)
    d.rectangle((x, top-29, x+6, top-10), color)
    text(d, x+15, top-20, title, 20, bold=True)
    text(d, x+420, top-20, caption, 16, MUTED, anchor="rm")
    text(d, x+638, top-20, status, 18, bold=True, anchor="rm")
    image.paste(tile, (x, top))


def compare(image, c, t, frame, arms):
    for slot, arm in enumerate(arms):
        tile = frame.copy()
        d = ImageDraw.Draw(tile)
        track = c.points[arm]
        color = COLORS[arm]
        if t:
            trail = np.rint(track[max(0, t-FPS):t+1]).astype(int)
            segment(d, [tuple(q) for q in trail.tolist()], color, 2)
        ball(tile, track[t], color)
        contact(d, c.xy[3, t])
        if arm == "Truth":
            caption, status = "", "Joint motion"
        else:
            caption = f"Mean   {c.errors[arm][1:].mean():.2f} px"
            x, y = track[t]
            note = "Outside   " if not (0 <= x < 640 and 0 <= y < 360) else ""
            status = f"{note}{c.errors[arm][t]:.2f} px"
        panel(image, slot, tile, f"{arm}    {TITLES[arm]}", color, caption, status)


def components(image, c, t, frame, origin):
    """A is fixed. B-A and D-B are additive screen vectors in the moving view.
    C-A is a separate measurement in the initial view.
    """
    a, b, initial, joint = c.xy[:, t]
    g0, g3 = c.points["G0"][t], c.points["G3"][t]
    descriptions = [
        (frame, "B    Camera only", CAMERA, a, b, None, "B − A", f"{norm(b-a):.1f} px"),
        (origin, "C    Body only", BODY, a, None, initial, "C − A", f"{norm(initial-a):.1f} px"),
        (frame, "D    Joint truth", COLORS["Truth"], a, b, joint, f"Body   {norm(joint-b):.1f} px", f"Net   {norm(joint-a):.1f} px"),
        (frame, "G3    Joint estimate", COLORS["G4"], a, g0, g3, f"Anchor err.   {c.anchor_error[t]:.1f} px", f"Error   {c.errors['G3'][t]:.1f} px"),
    ]
    for slot, (scene, title, color, start_at, anchor, target, note, result) in enumerate(descriptions):
        tile = scene.copy()
        d = ImageDraw.Draw(tile)
        if anchor is not None:
            segment(d, (*point(start_at), *point(anchor)), CAMERA)
        if target is not None:
            base = start_at if anchor is None else anchor
            segment(d, (*point(base), *point(target)), BODY)
            ball(tile, target, color)
        start(d, start_at)
        if anchor is not None:
            diamond(d, anchor)
        if slot >= 2:
            contact(d, joint)
        panel(image, slot, tile, title, color, note, result)


def pages(c, title, arms, only=None):
    layout = header(c, title, arms)
    rgb = c.images()
    origin = Image.fromarray(rgb[0])
    for t in range(len(rgb)) if only is None else [only]:
        frame = Image.fromarray(rgb[t])
        image = layout.copy()
        clock(ImageDraw.Draw(image), c, t)
        if arms:
            compare(image, c, t, frame, arms)
        else:
            components(image, c, t, frame, origin)
        yield image


def video(path, ffmpeg, sections, arms):
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-s", f"{PAGE[0]}x{PAGE[1]}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "3",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for title, c in sections:
            print(path.name, title, c.index, flush=True)
            for page in pages(c, title, arms):
                process.stdin.write(page.tobytes())
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def render(data, out, ffmpeg):
    test = list(clips(data, out, "test"))
    long = list(clips(data, out, "long"))
    main, detail, stress, failure = choose(test, long)
    worst = failure.record()
    image = next(pages(failure, "Largest G3 error in the short test", FAILURE, worst["G3_peak_frame"]))
    image.save(out / "failure.png")
    groups = (("comparison", main, COMPARISON), ("decomposition", detail, None), ("stress", stress, STRESS))
    meta = dict(fps=FPS, size=PAGE, failure=worst, failure_panels=FAILURE,
                selection="Nearest median G3 mean error per special group, excluding frame zero. "
                          "For long clips use the median among moving camera and body pairs. "
                          "The failure uses the largest G3 contact error after initialization in test D.",
                overlays="Display-only 12 px spheres. White ticks mark true D contact. All errors in pixels. "
                         "The decomposition uses camera B-A and body D-B. C-A is from the initial view. "
                         "The reference estimate uses G0. The estimated body offset is G3-G0.")
    for name, sections, arms in groups:
        video(out / f"{name}.mp4", ffmpeg, sections, arms)
        meta[name] = dict(panels=arms or ("B", "C", "D", "G3"),
                          frames=sum(len(c.actions)+1 for _, c in sections),
                          clips=[dict(title=title, **c.record()) for title, c in sections])
    (out / "examples.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data_g")
    parser.add_argument("--out", type=Path, default=ROOT / "joint_20261227")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                        shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()
    render(args.data, args.out, args.ffmpeg)
