"""Inspect held-out 007-E foot contacts after assessment using archived predictions."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ARMS = ("Truth", "E0", "E1", "E2", "E3", "E4")
TITLES = ("Simulator", "Frozen C", "Tracker 004", "Template", "Learned", "Learned + motion")
HUES = ("#45c69e", "#f07567", "#b195df", "#eda641", "#7fcad0", "#519cff")
REPLAY = (0, 1, 3, 5)
MOTIONS = ("translation", "pitch", "approach", "mixed")
PAPER, INK, GRAY, RULE = "#f4f7fa", "#162e42", "#50687a", "#c2d0dc"
RADIUS = 17
PAGE = (1344, 1040)


@lru_cache(None)
def _font(size, strong):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if strong else
                 ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _text(d, x, y, message, size=17, color=INK, strong=False, anchor="lm"):
    d.text((x, y), message, fill=color, font=_font(size, strong), anchor=anchor)


def _sphere(image, pos, hue):
    """Subpixel contact at pos. Fixed screen radius and a soft shadow for all arms."""
    px, py = pos
    left, top = max(int(px)-47, 0), max(int(py)-38, 0)
    right, bottom = min(int(px)+53, image.width), min(int(py)+15, image.height)
    if right <= left or bottom <= top:
        return
    box = left, top, right, bottom
    base = np.asarray(image.crop(box)).astype(np.float32)
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    x, y = (x-px)/RADIUS, (y-py)/RADIUS
    shadow = (.31*np.exp(-((x-.34)**2 + 9*y*y)) +
              .43*np.exp(-6*(x*x + 10*y*y)))
    base *= (1-shadow[..., None])
    y += 1
    r = np.hypot(x, y)
    alpha = np.clip((1-r)*RADIUS+.5, 0, 1)[..., None]
    z = np.sqrt(np.maximum(0, 1-r*r))
    diffuse = np.maximum(0, -.45*x-.68*y+.58*z)
    rim = (1-z)**3
    highlight = np.clip(-.25*x-.38*y+.89*z, 0, 1)**42
    paint = np.array(list(bytes.fromhex(hue[1:])), dtype=np.float32)
    rgb = paint*(.41+.72*diffuse[..., None]) + (145*highlight+45*rim)[..., None]
    lit = (1-alpha)*base + alpha*rgb.clip(0, 255)
    image.paste(Image.fromarray(lit.round().astype(np.uint8)), box)


def _target(image, pos):
    """Three small ticks surround the physical foot contact, leaving the sphere visible."""
    x, y = np.rint(pos).astype(int).tolist()
    d = ImageDraw.Draw(image)
    for a, b in ((-1, 0), (1, 0), (0, 1)):
        line = x+4*a, y+4*b, x+11*a, y+11*b
        d.line(line, INK, 5)
        d.line(line, "white", 2)


def _track(out, data, index):
    name = f"clip_{index:04d}.npz"
    with np.load(data / "test" / name) as source, np.load(out / "test" / name) as pred:
        if (source["vis"] != 0).any() or int(source["fps"]) != 15:
            raise ValueError(f"Expected 15 Hz, always visible targets in {name}")
        xy = np.stack([source["xy"], *[pred[a+"_xy"] for a in ARMS[1:]]]).astype(float)
        vis = np.stack([source["vis"], *[pred[a+"_vis"] for a in ARMS[1:]]])
        if xy.shape != (6, 48, 4, 2) or vis.shape != xy.shape[:-1]:
            raise ValueError(f"Expected 48 frames and 4 queries per scene in {name}")
        if not np.isfinite(xy[list(REPLAY)]).all() or not np.isfinite(xy[vis == 0]).all():
            raise ValueError(f"Missing predicted coordinates in {name}")
        return xy, vis, str(source["kind"]), str(source["surface"])


def _cases(xy, vis, kinds):
    """Four median tracks and four diagnostic tracks. Replay each one in full."""
    error = np.linalg.norm(xy-xy[:, :1], axis=-1)
    means = error[:, :, 1:].mean(axis=2)
    typical = means[:, [1, 3, 5]].mean(axis=1)
    x, y = xy[:, 0].transpose(3, 0, 1, 2)
    room = ((x > 20) & (x < 620) & (y > 36) & (y < 346)).all(axis=1)
    cases = []
    used = np.zeros_like(room)

    def add(label, flat, frame):
        i, j = map(int, np.unravel_index(flat, room.shape))
        cases.append((label, i, j, int(frame[i, j])))
        used[i, j] = True

    peak = np.argmax(error[:, 5, 1:], axis=1)+1
    nearest = 1+np.argmin(abs(error[:, [1, 3, 5], 1:].mean(axis=1)-typical[:, None]), axis=1)
    for motion in MOTIONS:
        mask = np.broadcast_to((kinds == motion)[:, None], room.shape)
        delta = abs(typical-np.median(typical[mask]))
        pool = mask & room if (mask & room).any() else mask
        add("Typical track", np.argmin(np.where(pool, delta, np.inf)), nearest)
    difference = error[:, 1, 1:]-error[:, 5, 1:]
    for sign, label in ((1, "Largest E4 gain over E0"), (-1, "Largest E4 loss to E0")):
        change = sign*difference.mean(axis=1)
        if np.max(change) <= 0:
            label = "Closest E4 and E0 means"
        add(label, np.argmax(change), 1+np.argmax(sign*difference, axis=1))
    add("High residual error in E4", np.argmax(np.where(used, -np.inf, means[:, 5])), peak)
    missed = vis[:, 5, 1:] != 0
    lost = np.where(used, 0, missed.sum(axis=1))
    if lost.any():
        add("E4 hides a visible target", np.argmax(lost), 1+missed.argmax(axis=1))
    else:
        motion = np.linalg.norm(np.diff(xy[:, 5, 1:]-xy[:, 0, 1:], axis=1), axis=-1)
        jump = np.where(used, -np.inf, motion.max(axis=1))
        add("E4 displacement spike", np.argmax(jump), 2+motion.argmax(axis=1))
    return cases


def _chart_x(t, end):
    return 304+(t-1)*1015/(end-1)


def _chart(d, errors, arms):
    end = errors.shape[1]
    limit = max(5, int(np.ceil(errors[list(arms)].max()/5))*5)
    _text(d, 24, 943, "Position error", 19, INK, True)
    for k, arm in enumerate(arms[1:]):
        x = 24+k*81
        d.rectangle((x, 980, x+20, 984), HUES[arm])
        _text(d, x+28, 981, ARMS[arm], 17, INK, True)
    for y, value in ((929, f"{limit} px"), (1007, "0")):
        _text(d, 290, y, value, 14, GRAY, anchor="rm")
        d.line((304, y, 1319, y), RULE)
    for arm in arms[1:]:
        points = [(_chart_x(t, end), 1007-78*e/limit) for t, e in enumerate(errors[arm], 1)]
        d.line(points, HUES[arm], 3, joint="curve")
    for t in (1, (end+1)//4, (end+1)//2, 3*(end+1)//4, end):
        _text(d, _chart_x(t, end), 1022, str(t), 13, GRAY, anchor="mm")


def _sheet():
    plate = Image.new("RGB", (1540, 1768), PAPER)
    d = ImageDraw.Draw(plate)
    _text(d, 26, 37, "Familiar    /    Desk contact", 32, INK, True)
    _text(d, 1514, 37, "007-E     /     SIMULATED TEST", 18, GRAY, True, "rm")
    _text(d, 26, 84, "White ticks mark the true contact. Each tile magnifies the same 120 × 64 px area by 2×.", 19, GRAY)
    _text(d, 1514, 84, "Distances in original pixels", 18, GRAY, anchor="rm")
    for a in range(6):
        x = 25+250*a
        d.rectangle((x, 115, x+6, 133), HUES[a])
        _text(d, x+16, 123, f"{ARMS[a]}    {TITLES[a]}", 19, INK, True)
    _text(d, 25, 1737, "The first four rows show typical tracks for each motion. "
          "The other rows illustrate selected outcomes. See examples.json for the sampling rule.", 16, GRAY)
    return plate


def _tiles(plate, seq, tiles, label, motion, meta, frame, truth, error, visible, points):
    d = ImageDraw.Draw(plate)
    top = 153+195*seq
    d.line((25, top, 1515, top), RULE)
    _text(d, 25, top+17, f"{seq+1:02}    {motion}    /    {label}", 18, INK, True)
    _text(d, 1515, top+17, f"{meta}     /     Frame {frame:02}", 16, GRAY, anchor="rm")
    u, v = np.rint(truth).astype(int).tolist()
    box = u-60, v-44, u+60, v+20
    for a, tile in enumerate(tiles):
        x = 25+250*a
        crop = tile.crop(box).resize((240, 128), Image.Resampling.BICUBIC)
        plate.paste(crop, (x, top+34))
        status = "Shown" if visible[a] else "Hidden"
        if visible[a] and not (-60 <= points[a, 0]-u < 60 and -44 <= points[a, 1]-v < 20):
            status = "Foot off crop"
        _text(d, x, top+176, status if a else "Target", 16, GRAY)
        if a:
            value = f"{error[a]:.2f} px" if np.isfinite(error[a]) else "No estimate"
            _text(d, x+240, top+176, value, 17, INK, True, "rm")


def _scene(out, data, case, seq, xy, vis, motion, surface, sheet, split="test", arms=REPLAY):
    label, i, j, focus = case
    with np.load(data / split / f"clip_{i:04d}.npz") as clip:
        frames = clip["rgb"]
    points, visible = xy[i, :, :, j], vis[i, :, :, j] == 0
    errors = np.linalg.norm(points-points[:1], axis=-1)
    meta = f"{surface.replace('_', ' ').title()}    /    Clip {i:04}    /    Anchor {'ABCD'[j]}"
    page = Image.new("RGB", PAGE, PAPER)
    d = ImageDraw.Draw(page)
    _text(d, 24, 26, f"{seq+1:02}    {motion}    /    {label}", 25, INK, True)
    _text(d, 1320, 26, "007-E     /     FAMILIAR     /     SIMULATION", 17, GRAY, True, "rm")
    _text(d, 24, 62, meta, 18, GRAY)
    _text(d, 1320, 62, "White ticks mark the true contact.    640 × 360    /    15 Hz", 17, GRAY, anchor="rm")
    d.line((24, 84, 1319, 84), RULE)
    _chart(d, errors[:, 1:], arms)
    end = len(frames)-1
    for t, frame in enumerate(frames):
        full = page.copy()
        draw = ImageDraw.Draw(full)
        _text(draw, 672, 62, f"Frame {t:02} / {end}", 18, INK, True, "mm")
        if t:
            cursor = _chart_x(t, end)
            draw.line((cursor, 925, cursor, 1011), "white", 5)
            draw.line((cursor, 925, cursor, 1011), INK, 2)
        tiles = {}
        for a in range(6) if t == focus else arms:
            tile = Image.fromarray(frame)
            if visible[a, t]:
                _sphere(tile, points[a, t], HUES[a])
            if a == 5:
                clean = tile.copy()
            _target(tile, points[0, t])
            tiles[a] = tile
        for k, a in enumerate(arms):
            x, y = 24+656*(k % 2), 127+406*(k // 2)
            full.paste(tiles[a], (x, y))
            draw.rectangle((x, y-30, x+6, y-12), HUES[a])
            _text(draw, x+16, y-22, f"{ARMS[a]}    {TITLES[a]}", 20, INK, True)
            if not t:
                score = "Initial click"
            elif a:
                score = f"{errors[a,t]:.2f} px"
                if not visible[a, t]:
                    score = "Hidden    /    " + score
                _text(draw, x+314, y-22, f"Mean  {errors[a,1:].mean():.2f} px", 16, GRAY)
            else:
                score = "Physical contact"
            _text(draw, x+640, y-22, score, 18, INK, True, "rm")
        if t == focus:
            _tiles(sheet, seq, [tiles[a] for a in range(6)], label, motion, meta, t,
                   points[0, t], errors[:, t], visible[:, t], points[:, t])
        yield full, clean


def _encoder(ffmpeg, path, size):
    return subprocess.Popen([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format",
                             "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", "15", "-i", "-",
                             "-an", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
                             "-threads", "3", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             str(path)], stdin=subprocess.PIPE)


def stress(out, data, ffmpeg):
    """Show the worst E4 static jump and a camera loop near median E4 track error."""
    with _encoder(ffmpeg, out / "stress.mp4", PAGE) as movie:
        for seq, split in enumerate(("static", "long")):
            points, states, surfaces = [], [], []
            for path in sorted((out / split).glob("clip_*.npz")):
                with np.load(path) as d:
                    points.append(np.stack([d["truth"], *[d[a+"_xy"] for a in ARMS[1:]]]))
                    states.append(np.stack([np.zeros_like(d["E0_vis"]), *[d[a+"_vis"] for a in ARMS[1:]]]))
                    surfaces.append(str(d["surface"]))
            xy, vis = np.stack(points), np.stack(states)
            residual = xy[:, 5, 1:] - xy[:, 0, 1:]
            if split == "static":
                metric = np.linalg.norm(np.diff(residual, axis=1), axis=-1).max(axis=1)
                label = "Largest E4 jump"
            else:
                mean = np.linalg.norm(residual, axis=-1).mean(axis=1)
                metric = -abs(mean-np.median(mean))
                label = "Near median E4 track error"
            i, j = map(int, np.unravel_index(metric.argmax(), metric.shape))
            case = (label, i, j, -1)
            print(split, i, j)
            for page, _ in _scene(out, data, case, seq, xy, vis, split.title(),
                                  surfaces[i], None, split=split, arms=(0,1,4,5)):
                movie.stdin.write(page.tobytes())
    if movie.returncode:
        raise subprocess.CalledProcessError(movie.returncode, movie.args)


def render(out, data):
    ffmpeg = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Set FFMPEG_BINARY to an FFmpeg build with libx264")
    xy, vis, kinds, surfaces = map(np.stack, zip(*(_track(out, data, i) for i in range(128))))
    if any((kinds == m).sum() != 32 for m in MOTIONS):
        raise ValueError("Expected 32 held-out scenes for each of the four camera motions")
    cases = _cases(xy, vis, kinds)
    sheet = _sheet()
    index = []
    with _encoder(ffmpeg, out / "comparison.mp4", PAGE) as compare, \
            _encoder(ffmpeg, out / "clean.mp4", (640, 360)) as clean:
        for seq, case in enumerate(cases):
            label, i, j, focus = case
            index.append(dict(sequence=seq+1, clip=i, anchor=j, motion=str(kinds[i]),
                              surface=str(surfaces[i]), still_frame=focus, label=label))
            for page, tile in _scene(out, data, case, seq, xy, vis, str(kinds[i]).title(),
                                     str(surfaces[i]), sheet):
                compare.stdin.write(page.tobytes())
                clean.stdin.write(tile.tobytes())
    for proc in (compare, clean):
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, proc.args)
    sheet.save(out / "examples.png")
    meta = dict(rate_hz=15, frames_per_track=48, sphere_radius_px=RADIUS, examples=index,
                selection="The first four tracks minimize distance from the median per motion of "
                          "track mean error averaged equally over E0, E2 and E4. Prefer tracks "
                          "with room for the sphere at the true contact. The first four stills "
                          "use the frame closest to that track's three-arm mean error. Other examples show "
                          "extreme E0 to E4 changes, high E4 error and missed displays or jumps. "
                          "Frame zero excluded from ranking and mean errors. Indices are zero based.")
    (out / "examples.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Rendered {len(cases)*48} matched frames per video to {out}")
    stress(out, data, ffmpeg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("runs/007_spatial_memory/data_e"))
    options = parser.parse_args()
    render(options.out, options.data)
