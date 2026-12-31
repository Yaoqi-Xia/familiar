"""Render 007-F diagnostics from frozen predictions, with no model or simulator calls."""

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


ARMS = ("Truth", "F0", "F1", "F2", "F3", "F4")
TITLES = ("Simulator", "Fixed click", "Integrated actions", "Agent memory",
          "Body feedback", "Body + mask")
HUES = ("#35c395", "#f07567", "#ac8be0", "#eca02b", "#23aec3", "#518df9")
INK, GRAY, PAPER, RULE = "#142d42", "#526b7d", "#f4f7fa", "#c2d0dc"
FPS, PAGE = 15, (1344, 1040)
STANDARD, STRESS = (0, 2, 3, 4), (0, 3, 4, 5)


@dataclass
class Track:
    path: Path
    index: int
    kind: str
    surface: str
    pair: int
    actions: np.ndarray
    xy: np.ndarray
    error: np.ndarray
    radius: float

    @property
    def focus(self):
        if self.path.parent.name == "long":
            return len(self.actions)
        return int(np.linalg.norm(self.xy[0] - self.xy[0, 0], axis=-1).argmax())

    def scene(self):
        with np.load(self.path) as sample:
            return Image.fromarray(sample["rgb"])


def _tracks(data, out, split):
    with np.load(out / f"{split}.npz") as archive:
        predictions = np.stack([archive[a] for a in ARMS[1:]], axis=1)
    for i, pred in enumerate(predictions):
        path = data / split / f"clip_{i:04d}.npz"
        with np.load(path) as sample:
            actions = sample["actions"]
            xy = np.concatenate([sample["xy"][None], pred]).astype(float)
            if xy.shape != (6, len(actions)+1, 2) or not np.isfinite(xy).all():
                raise ValueError(f"Invalid trajectory in {path}")
            if not np.allclose(xy[:, 0], xy[0, 0], atol=1e-3):
                raise ValueError(f"Expected a shared initial click in {path}")
            # One 25 mm reference at initialization sets the display size for every
            # arm. No future contact label determines a sphere's size or position.
            x, y = sample["world"][0]
            ref = sample["H"] @ np.array([x+0.025, y, 1.])
            radius = np.linalg.norm(ref[:2]/ref[2] - xy[0, 0])
            if not 0 < radius < 180:
                raise ValueError(f"Invalid initial reference radius in {path}")
            yield Track(path, i, str(sample["kind"]), str(sample["surface"]),
                        int(sample["pair"]), actions, xy,
                        np.linalg.norm(xy-xy[:1], axis=-1), float(radius))


def _typical(tracks, kind):
    candidates = [item for item in tracks if item.kind == kind]
    if not candidates:
        raise ValueError(f"Missing motion {kind}")
    scores = np.array([item.error[2:, 1:].mean() for item in candidates])
    return candidates[np.argmin(abs(scores - np.median(scores)))]


def _counterfactual(tracks):
    groups = {}
    for item in tracks:
        if item.pair >= 0:
            groups.setdefault(item.pair, []).append(item)
    peaks = []
    pairs = list(groups.values())
    for a, b in pairs:
        if (not np.allclose(a.xy[0, 0], b.xy[0, 0])
                or np.array_equal(a.actions, b.actions)):
            raise ValueError(f"Expected different commands from one click in pair {a.pair}")
        peaks.append(np.linalg.norm(a.xy[0]-b.xy[0], axis=-1).max())
    if not pairs:
        raise ValueError("Missing counterfactual pairs")
    a, b = pairs[np.argmin(abs(np.array(peaks) - np.median(peaks)))]
    if a.scene().tobytes() != b.scene().tobytes():
        raise ValueError(f"RGB differs within pair {a.pair}")
    return a, b


@lru_cache(None)
def _font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _text(d, x, y, message, size=17, color=INK, bold=False, anchor="lm"):
    d.text((x, y), message, fill=color, font=_font(size, bold), anchor=anchor)


def _sphere(image, pos, radius, hue):
    """Shade a small patch with a subpixel foot at pos. Clip at the viewport edge."""
    px, py = pos
    left, top = max(int(px-2*radius), 0), max(int(py-2*radius-2), 0)
    right, bottom = min(int(px+3*radius), image.width), min(int(py+radius), image.height)
    if right <= left or bottom <= top:
        return
    box = left, top, right, bottom
    base = np.asarray(image.crop(box)).astype(np.float32)
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    x, y = (x-px)/radius, (y-py)/radius
    base *= (1-.35*np.exp(-((x-.3)**2+9*y*y))-.4*np.exp(-6*(x*x+10*y*y)))[..., None]
    y += 1
    r = np.hypot(x, y)
    alpha = np.clip((1-r)*radius+.5, 0, 1)[..., None]
    z = np.sqrt(np.maximum(0, 1-r*r))
    diffuse = np.maximum(0, -.45*x-.68*y+.58*z)
    highlight = np.clip(-.25*x-.38*y+.89*z, 0, 1)**42
    paint = np.array(list(bytes.fromhex(hue[1:])), dtype=np.float32)
    rgb = paint*(.41+.72*diffuse[..., None]) + (145*highlight+45*(1-z)**3)[..., None]
    lit = (1-alpha)*base + alpha*rgb.clip(0, 255)
    image.paste(Image.fromarray(lit.round().astype(np.uint8)), box)


def _tile(scene, tracks, arm, t):
    tile = scene.copy()
    d = ImageDraw.Draw(tile)
    for track, hue in zip(tracks, (HUES[arm], "#f7fbff")):
        points = [tuple(p) for p in track.xy[arm, :t+1].round().tolist()]
        d.line(points, INK, 5, joint="curve")
        d.line(points, hue, 3, joint="curve")
        x, y = points[0]
        d.ellipse((x-4, y-4, x+4, y+4), hue, INK, 2)
        _sphere(tile, track.xy[arm, t], track.radius, hue)
    for track in tracks:
        x, y = track.xy[0, t].round().tolist()
        for a, b in ((-1, 0), (1, 0), (0, 1)):
            line = x+4*a, y+4*b, x+11*a, y+11*b
            d.line(line, INK, 5)
            d.line(line, "white", 2)
    return tile


def _command(d, x, label, actions, t):
    """Desk-frame command executed to reach frame t. Positive y points away."""
    dx, dy = actions[t-1] if t else (0, 0)
    d.ellipse((x-27, 16, x+27, 70), "white", RULE, 2)
    d.line((x-22, 43, x+22, 43), RULE, 1)
    d.line((x, 21, x, 65), RULE, 1)
    u, v = x+22*dx, 43-22*dy
    d.line((x, 43, u, v), INK, 3)
    d.ellipse((u-4, v-4, u+4, v+4), INK)
    _text(d, x+40, 29, label, 16, INK, True)
    state = f"{dx:+.2f}   {dy:+.2f}" if dx or dy else "Stopped" if t else "Initial click"
    _text(d, x+40, 56, state, 17, GRAY)


def _chart_x(t, end):
    return 300 + 1012*t/end


def _scene(tracks, title, arms):
    first = tracks[0]
    end = len(first.actions)
    errors = np.mean([item.error for item in tracks], axis=0)
    paired = len(tracks) == 2
    scene = first.scene()
    page = Image.new("RGB", PAGE, PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 29, title, 26, INK, True)
    ids = " + ".join(f"{item.index:03}" for item in tracks)
    _text(d, 24, 62, f"Familiar   /   007-F   /   {first.path.parent.name.upper()}   {ids}   /   "
          f"{first.surface}   /   White ticks mark true contact", 16, GRAY)
    d.line((24, 85, 1320, 85), RULE)
    _text(d, 24, 938, "Mean error of A and B" if paired else "Contact error", 19, INK, True)
    _text(d, 24, 968, "Simulation    /    15 Hz", 16, GRAY)
    limit = max(5, 5*int(np.ceil(errors[list(arms)].max()/5)))
    for y, value in ((925, f"{limit} px"), (1005, "0")):
        _text(d, 288, y, value, 15, GRAY, anchor="rm")
        d.line((300, y, 1312, y), RULE)
    for i, a in enumerate(arms[1:]):
        x = 24+i*77
        d.rectangle((x, 998, x+20, 1002), HUES[a])
        _text(d, x+28, 999, ARMS[a], 17, INK, True)
        curve = [(_chart_x(t, end), 1005-80*e/limit) for t, e in enumerate(errors[a])]
        d.line(curve, HUES[a], 3, joint="curve")
    for t in np.linspace(0, end, 5):
        _text(d, _chart_x(t, end), 1022, f"{t/FPS:g} s", 14, GRAY, anchor="mm")

    for t in range(end+1):
        image = page.copy()
        d = ImageDraw.Draw(image)
        _text(d, 814, 29, f"{t/FPS:.2f} s", 21, INK, True, "rm")
        _text(d, 814, 58, f"Step  {t} / {end}", 17, GRAY, anchor="rm")
        if paired:
            _command(d, 920, "A    Color", first.actions, t)
            _command(d, 1158, "B    White", tracks[1].actions, t)
        else:
            _command(d, 1158, "Action    X / Y", first.actions, t)
        cursor = _chart_x(t, end)
        d.line((cursor, 922, cursor, 1008), "white", 5)
        d.line((cursor, 922, cursor, 1008), INK, 2)
        for k, a in enumerate(arms):
            x, y = 24+656*(k % 2), 128+406*(k // 2)
            image.paste(_tile(scene, tracks, a, t), (x, y))
            d.rectangle((x, y-30, x+6, y-12), HUES[a])
            _text(d, x+16, y-22, f"{ARMS[a]}    {TITLES[a]}", 20, INK, True)
            if a and paired:
                score = f"A   {first.error[a, t]:.2f} px     /     B   {tracks[1].error[a, t]:.2f} px"
            elif a:
                score = f"{errors[a, t]:.2f} px"
                _text(d, x+316, y-22, f"Mean   {errors[a, 1:].mean():.2f} px", 16, GRAY)
            else:
                score = "Two actions from one click" if paired else "Physical contact"
            _text(d, x+640, y-22, score, 18, INK, True, "rm")
        yield image


def _sheet(items):
    page = Image.new("RGB", (2056, 172+256*len(items)), PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 35, "Familiar    /    Logical body on a desk", 31, INK, True)
    _text(d, 2032, 35, "007-F     /     SIMULATED MOTION", 21, GRAY, True, "rm")
    _text(d, 24, 78, "Each row uses one crop for all methods. The dot marks the click. "
          "White ticks mark the true contact. Distances refer to the original 640 × 360 view.", 19, GRAY)
    for a in range(6):
        x = 24+338*a
        d.rectangle((x, 110, x+6, 130), HUES[a])
        _text(d, x+16, 120, f"{ARMS[a]}    {TITLES[a]}", 20, INK, True)
    for row, (title, item) in enumerate(items):
        top = 148 + row*256
        scene, t = item.scene(), item.focus
        d.line((24, top, 2032, top), RULE)
        _text(d, 24, top+20, f"{row+1:02}    {title}", 19, INK, True)
        _text(d, 2032, top+20, f"{item.path.parent.name.upper()}   {item.index:03}    /    "
              f"{item.surface}    /    Step {t} of {len(item.actions)}", 17, GRAY, anchor="rm")
        points = item.xy[:, :t+1].reshape(-1, 2).clip([0, 0], [639, 359])
        lo, hi = points.min(axis=0)-[30, 2*item.radius+8], points.max(axis=0)+[30, 20]
        scale = min(1, max(.35, *((hi-lo)/[640, 360])))
        size = np.rint(np.array([640, 360])*scale)
        origin = np.rint((lo+hi-size)/2).clip(0, [640, 360]-size)
        box = (*origin, *(origin+size))
        for a in range(6):
            x = 24+338*a
            tile = _tile(scene, [item], a, t)
            page.paste(tile.crop(box).resize((320, 180), Image.Resampling.LANCZOS), (x, top+38))
            if a:
                u, v = item.xy[a, t]
                status = "Off screen" if not (0 <= u < 640 and 0 <= v < 360) else "Contact error"
                _text(d, x, top+233, status, 16, GRAY)
                _text(d, x+320, top+233, f"{item.error[a, t]:.2f} px", 17, INK, True, "rm")
            else:
                _text(d, x, top+233, "Simulator contact", 16, GRAY)
    return page


def _video(ffmpeg, path, sections, arms):
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-s", f"{PAGE[0]}x{PAGE[1]}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-threads", "3",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as movie:
        for title, tracks in sections:
            print(path.name, title, [track.index for track in tracks], flush=True)
            for image in _scene(tracks, title, arms):
                movie.stdin.write(image.tobytes())
    if movie.returncode:
        raise subprocess.CalledProcessError(movie.returncode, command)


def _distance_audit(test, out, ffmpeg):
    """Describe post-test errors by true displacement and expose the largest F1 miss."""
    error = np.stack([item.error[:, 1:] for item in test])
    # F0 holds the click, so its error equals true displacement from that click.
    distance = error[:, 1]
    rows = []
    for start, end in ((0, 50), (50, 100), (100, 150), (150, None)):
        mask = distance >= start
        if end is not None:
            mask &= distance < end
        if not mask.any():
            continue
        row = dict(min_inclusive=start, max_exclusive=end, n=int(mask.sum()))
        for i in range(2, len(ARMS)):
            values = error[:, i][mask]
            row[ARMS[i]] = dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)))
        rows.append(row)
    worst = max(test, key=lambda item: item.error[2].max())
    group = [item for item in test if item.pair == worst.pair] if worst.pair >= 0 else [worst]
    summary = dict(displacement_px=rows, max_F1=float(worst.error[2].max()),
                   test_clip=worst.index, frame=int(worst.error[2].argmax()),
                   replay=[item.index for item in group])
    (out / "distance.json").write_text(json.dumps(summary, indent=2))
    title = "Largest F1 miss   /   Test"
    _video(ffmpeg, out / "failure.mp4", [(title, group)], (0, 2, 3, 5))
    _sheet([(f"F1 failure   /   {item.kind}", item) for item in group]).save(out / "failure.png")


def render(data, out, ffmpeg):
    test = list(_tracks(data, out, "test"))
    long = list(_tracks(data, out, "long"))
    _distance_audit(test, out, ffmpeg)
    main = [(title, _typical(test, kind)) for kind, title in
            [("straight", "Straight motion"), ("varying", "Speed changes"),
             ("stop_go", "Stop and go"), ("reversal", "Reversal"), ("piecewise", "Changing direction")]]
    a, b = _counterfactual(test)
    extended = [("Stationary for 30 seconds", _typical(long, "still")),
                ("Rectangle for 30 seconds", _typical(long, "rectangle"))]
    items = main + [("Same scene   /   Action A", a), ("Same scene   /   Action B", b)] + extended
    _sheet(items).save(out / "examples.png")
    meta = dict(
        fps=FPS, comparison=[ARMS[a] for a in STANDARD], stress=[ARMS[a] for a in STRESS],
        selection="Within each motion, minimize distance to median clip mean error over F1-F4 "
                  "excluding initialization. Pick the pair nearest median peak truth separation. "
                  "Stills show maximum displacement from the click for test and final step for long. "
                  "Play both paired traces simultaneously in stress. Indices are zero based.",
        display="Constant radius from the initial 25 mm +X projection, for replay only.",
        examples=[dict(title=title, split=item.path.parent.name, clip=item.index,
                       kind=item.kind, pair=item.pair, frame=item.focus, radius_px=item.radius,
                       steps=len(item.actions)) for title, item in items])
    (out / "examples.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _video(ffmpeg, out / "comparison.mp4", [(title, [item]) for title, item in main], STANDARD)
    _video(ffmpeg, out / "stress.mp4", [("Same scene, different commands", [a, b])] +
           [(title, [item]) for title, item in extended], STRESS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("runs/007_spatial_memory/data_f"))
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                        shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()
    render(args.data, args.out, args.ffmpeg)
