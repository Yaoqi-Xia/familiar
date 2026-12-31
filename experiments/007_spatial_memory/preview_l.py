"""Replay the five locked 007-L projections against the same virtual foot target."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import scale_i as geo
else:
    import scale_i as geo


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
OLD, OUT = ROOT / "scale_20261228", ROOT / "perspective_l"
SIZE, FPS = (1664, 936), 15
INK, PAPER, GRAY, RULE = "#101c2b", "#f5f9ff", "#bdcfe0", "#32485f"
COLORS = ("#ffbc91", "#7ee3d1", "#d5bfff", "#96c7ff", "#ffdc76")
NAMES = {"P0": "H3 固定换算", "P1": "H3 共享身长", "P2": "仿真初始投影", "P3": "MoGe-2", "P4": "GeoCalib"}
W, H = 312, 198
X = tuple(28 + (W + 12) * i for i in range(5))
# Fixed before any L predictions. Within each type and duration, use the nearest
# archived H3-I4 mean to the median among fully feasible routes. Break ties by index.
CASES = (
    ("test", 60, "visible", "普通移动", 96, 1),
    ("test", 73, "far", "远离起点", 96, 1),
    ("test", 71, "exit", "出生点离开画面", 96, 1),
    ("test", 48, "weak", "弱纹理桌面", 96, 1),
    ("long", 9, "loop", "回到起点", 450, 3),
    ("long", 33, "sleep", "原地静止", 1800, 10),
)


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)


def label(d, x, y, s, size=21, color=PAPER, bold=False, right=False):
    d.text((x, y), s, fill=color, font=font(size, bold), anchor="rm" if right else "lm")


def metric(value, unit="px"):
    digits = 2 if unit == "L" else 1
    if value >= 10000:
        return f"{value:.1e} {unit}"
    return f"{value:.{digits}f} {unit}"


def read_predictions(f, target):
    points = np.stack([f[a] for a in NAMES]).astype(float)
    diameters = np.stack([f[a+"_size"] for a in NAMES]).astype(float)
    if (points.shape != (5, *target.shape) or not np.isfinite(points).all()
            or diameters.shape != points.shape[:2] or not np.isfinite(diameters).all()
            or np.any(diameters <= 0)):
        raise ValueError("Expected finite click-inclusive positions and positive projected diameters")
    np.testing.assert_allclose(points[:, 0], np.tile(target[0], (5, 1)), atol=.005, rtol=0)
    return points[:, 1:], diameters[:, 1:]


def crop_plan(points, target, diameters):
    """One magnification per clip and one identical region across all five panels."""
    pack = np.concatenate([points, target[None]])
    half = np.array([W-1, H-1]) / 2
    low = (pack - diameters[..., None] / 2).min(0)
    high = (pack + diameters[..., None] / 2).max(0)
    scale = np.clip(((2 * half - 26) / np.maximum(high - low, 1.)).min(), 1.25, 5.)
    center = np.clip((low + high) / 2, half / scale, [639., 359.] - half / scale)
    # A single divergent estimate must not shrink or displace the target.
    padding = (half - 18) / scale
    center = np.clip(center, target - padding, target + padding)
    return scale, half - scale * center


def mark(image, actual, prediction=None, diameter=None, color=None):
    d = ImageDraw.Draw(image)
    u, v = actual
    if prediction is not None:
        # Clip only the drawing segment. Error values use the unmodified prediction.
        delta = prediction - actual
        x, y = actual + delta / max(1., np.abs(delta).max() / (2*W))
        r = diameter / 2
        for stroke, width in ((INK, 4), (color, 2)):
            d.line((x, y, u, v), stroke, width)
            if r < 4*W and np.abs(delta).max() <= 2*W:
                d.ellipse((x-r, y-r, x+r, y+r), outline=stroke, width=width)
        d.ellipse((x-7, y-7, x+7, y+7), fill=color, outline=INK, width=2)
    for a, b in ((1, 0), (0, 1)):
        line = (u-10*a, v-10*b, u+10*a, v+10*b)
        d.line(line, INK, 6)
        d.line(line, PAPER, 3)


def template(index, errors, lengths, scale, fallback):
    split, group, _, title, _, _ = CASES[index]
    page = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(page)
    label(d, 28, 40, "007L   /   身长与透视", 30, PAPER, True)
    label(d, 448, 40, f"{index+1:02d}    {title}", 26, PAPER, True)
    label(d, 838, 40, f"{split.upper()}   {group:04d}", 21, GRAY)
    d.line((28, 80, 1636, 80), RULE, 2)
    label(d, 705, 124, "首帧几何来源", 21, GRAY)
    for x, name in ((1130, "当前误差"), (1296, "全程均值"), (1460, "桌面均值"), (1636, "终点误差")):
        label(d, x, 124, name, 20, GRAY, right=True)
    limit = max(5, int(np.ceil(errors.max() / 5))*5)
    for i, (arm, x, color) in enumerate(zip(NAMES, X, COLORS)):
        y = 183 + 60*i
        d.line((705, y-30, 1636, y-30), RULE)
        label(d, 705, y, arm, 23, color, True)
        name = NAMES[arm] + ("（回退）" if fallback.get(arm) else "")
        label(d, 766, y, name, 21)
        e = errors[i]
        for right, value in ((1296, metric(e.mean())), (1460, metric(lengths[i].mean(), "L")),
                             (1636, metric(e[-1]))):
            label(d, right, y, value, 22, right=True)
        label(d, x, 517, f"{arm}   {name}", 22, color, True)
        d.rectangle((x, 751, x+W-1, 822), fill="#1d2e42")
        d.line([(x + (W-1)*j/(len(e)-1), 819 - 64*v/limit) for j, v in enumerate(e)], color, 2)
    label(d, 28, 860, "白十字为统一虚拟目标，彩点为预测，彩圈直径为该处预测的一个身长（1 L）。", 20)
    label(d, 28, 901, "P2 仅供诊断。P3、P4 沿用 H3 的平面内方向。误差按原视频全部帧计算。", 19, GRAY)
    label(d, 1636, 860, f"各组同一裁剪区域   ·   原图的 {scale:.1f}×", 20, GRAY, right=True)
    label(d, 1636, 901, f"位置误差曲线   0 – {limit} px   ·   竖线为当前帧", 19, GRAY, right=True)
    return page


def frames(out, index, sample):
    split, group, kind, title, n, speed = CASES[index]
    file = Path(split) / f"group_{group:04d}.npz"
    with np.load(OLD / "clearance" / file) as audit:
        if not audit["safe"].all():
            raise ValueError(f"Infeasible I4 route {file}")
    with np.load(ROOT / "data_h" / file) as src:
        if str(src["kind"]) != kind or len(src["actions"]) != n or int(src["fps"]) != FPS:
            raise ValueError(f"Unexpected metadata in {file}")
        h, world = src["H"], src["world"]
        labels = geo.labels(h, world, False)
        travel = geo.norm(src["actions"].astype(float).cumsum(0)) / geo.NOMINAL
        anchor = src["anchor"][1:]
        outside = np.any((anchor < 0.) | (anchor > [639., 359.]), axis=1)
        rgb = src["rgb"][speed::speed].copy()
        if rgb.shape != (n//speed, 360, 640, 3):
            raise ValueError(f"Unexpected frame count in {file}")
    with np.load(out / "pred" / file) as data:
        points, size = read_predictions(data, labels["virtual"])
        fallback = {a: bool(data[a+"_fallback"].item()) for a in ("P3", "P4")}
    with np.load(OLD / "pred" / file) as archive:
        np.testing.assert_allclose(labels["virtual"], archive["virtual"], atol=.001, rtol=0)
    target = labels["virtual"][1:]
    inv = np.linalg.inv(h[1:])
    errors = geo.norm(points - target)
    lengths = geo.norm(geo.project(inv, points) - geo.project(inv, target)) / labels["length_m"]
    scale, offsets = crop_plan(points, target, np.vstack([size, labels["virtual_size"][1:]]))
    page = template(index, errors, lengths, scale, fallback)
    sample.update(split=split, group=group, kind=kind, title=title, speed=speed, steps=n,
                  origin_outside_steps=int(outside.sum()), scale=float(scale), fallback=fallback,
                  mean_px=dict(zip(NAMES, errors.mean(1).tolist())),
                  endpoint_px=dict(zip(NAMES, errors[:, -1].tolist())),
                  mean_L=dict(zip(NAMES, lengths.mean(1).tolist())))
    for tick, raw in zip(range(speed, n+1, speed), rgb, strict=True):
        t = tick-1
        image = page.copy()
        d = ImageDraw.Draw(image)
        full = Image.fromarray(raw)
        mark(full, target[t])
        image.paste(full, (28, 106))
        label(d, 1636, 40, f"{tick/FPS:.1f} s   /   {n/FPS:.1f} s     ·     {speed}×", 23, right=True)
        label(d, 705, 475, "出生点已出画" if outside[t] else "出生点在画面内", 19,
              COLORS[0] if outside[t] else GRAY)
        label(d, 1636, 475, f"距起点   {travel[t]:.2f} 个身长", 19, GRAY, right=True)
        mat = np.column_stack([np.eye(2)*scale, offsets[t]])
        crop = Image.fromarray(cv2.warpAffine(raw, mat, (W,H), flags=cv2.INTER_CUBIC))
        for i, (x, color) in enumerate(zip(X, COLORS)):
            label(d, 1130, 183 + 60*i, metric(errors[i,t]), 23, color, True, True)
            tile = crop.copy()
            p = points[i,t] * scale + offsets[t]
            mark(tile, target[t] * scale + offsets[t], p, size[i,t]*scale, color)
            if (p < 0).any() or (p > [W-1,H-1]).any():
                ImageDraw.Draw(tile).rectangle((0,0,118,35), fill=INK)
                label(ImageDraw.Draw(tile), 8, 18, "预测出框", 18, color)
            image.paste(tile, (x, 542))
            at = x + (W-1)*t/(n-1)
            d.line((at, 749, at, 824), PAPER, 2)
        yield tick, image


def render(out, ffmpeg):
    movie = out / "comparison.mp4"
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    count, samples = 0, []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for index in range(len(CASES)):
            sample = dict(first_video_frame=count)
            for tick, image in frames(out, index, sample):
                if index == 2 and tick == 96:
                    image.save(out / "comparison.png")
                process.stdin.write(image.tobytes())
                count += 1
            samples.append(sample)
            print(sample["split"], sample["group"], count, flush=True)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    decoded = 0
    video = cv2.VideoCapture(str(movie))
    try:
        if abs(video.get(cv2.CAP_PROP_FPS)-FPS) > .001:
            raise ValueError("Unexpected frame rate")
        while True:
            ok, image = video.read()
            if not ok:
                break
            if image.shape[:2] != SIZE[::-1]:
                raise ValueError("Unexpected frame shape")
            decoded += 1
    finally:
        video.release()
    if count != decoded or decoded != 714:
        raise ValueError(f"Expected 714 frames, wrote {count}, decoded {decoded}")
    meta = dict(size=SIZE, fps=FPS, frames=count, decoded=decoded, samples=samples, arms=NAMES,
                selection="Closest to median H3-I4 mean among feasible clips per kind and duration. "
                          "Lower index breaks ties. Fixed before reading L candidate estimates.",
                post_click_only=True, score_every_step=True, poster="test group 71 step 96")
    (out / "comparison.json").write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False,
                                                   indent=2), encoding="utf-8")
    print("Decoded", decoded, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                        shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render(args.out, args.ffmpeg)
