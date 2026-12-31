"""Render the 007-K four-way replay. All annotations follow inference."""
import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
OUT = ROOT / "projection_k"
SIZE, FPS = (1664, 936), 15
INK, PAPER, GRAY, RULE = "#111d2c", "#f4f9fd", "#b8c9d9", "#35475a"
NAMES = {"A": "原始 H3", "B": "新投影 + 原修正", "C": "新投影，不修正", "D": "新投影 + 重训修正"}
COLORS = ("#96c3ff", "#ffbd8d", "#cbb1ff", "#5fe1c2")
X = (28, 436, 844, 1252)
W = 384

# Same fixed samples as J5, chosen before seeing any K predictions.
CASES = (
    ("test", 26, "visible", "双向运动", 1),
    ("test", 35, "exit", "出生点离开画面", 1),
    ("test", 54, "loop", "绕圈回到原点", 1),
    ("long", 33, "sleep", "原地睡眠 120 秒", 10),
    ("test", 69, "exit", "压力样本 · H3 出画组平均误差最高", 1),
)


@lru_cache(None)
def font(size, bold):
    for name in (("msyhbd.ttc", "NotoSansCJK-Bold.ttc") if bold else ("msyh.ttc", "NotoSansCJK-Regular.ttc")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK for the Chinese captions")


def label(draw, x, y, string, size=20, fill=PAPER, bold=False, right=False):
    draw.text((x, y), string, fill=fill, font=font(size, bold), anchor="rm" if right else "lm")


def load_estimates(data, truth, h3):
    """Require click-inclusive arrays, then score every step after placement."""
    points = np.stack([data[name] for name in NAMES]).astype(np.float64)
    valid = np.stack([data[name + "_valid"] for name in NAMES])
    if (points.shape != (len(NAMES), *truth.shape) or valid.shape != points.shape[:2]
            or not np.isfinite(points).all() or not np.isin(valid, (0, 1)).all()):
        raise ValueError("Invalid prediction array or missing click")
    if h3.shape != truth.shape or not np.allclose(points[0, 1:], h3[1:], atol=.005, rtol=0):
        raise ValueError("Arm A does not reproduce the archived H3 positions")
    return points[:, 1:], valid[:, 1:].astype(bool)


def crop_plan(points, truth):
    """One fixed zoom per clip and one common crop per frame for all four arms."""
    pack = np.vstack((truth[None], points))
    extents = np.ptp(pack, axis=0).max(0)
    scale = max(.6, min(6., *([W - 44, 216 - 44] / np.maximum(extents, 1.))))
    half = np.array([W - 1, 215]) * .5
    center = (pack.max(0) + pack.min(0)) * .5
    center = np.clip(center, half / scale - .5, [639.5, 359.5] - half / scale)
    return scale, half - scale * center


def mark(tile, pred, actual, color):
    d = ImageDraw.Draw(tile)
    x, y = map(float, pred)
    u, v = map(float, actual)
    if np.hypot(x - u, y - v) > 10:
        d.line((u, v, x, y), INK, 5)
        d.line((u, v, x, y), color, 2)
    d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline=INK, width=2)
    for a, b in ((1, 0), (0, 1)):
        line = (u - 10 * a, v - 10 * b, u + 10 * a, v + 10 * b)
        d.line(line, INK, 6)
        d.line(line, PAPER, 3)


def template(index, error, zoom):
    split, group, _, title, _ = CASES[index]
    page = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(page)
    label(d, 28, 42, "007K   /   桌面落脚点对照", 29, PAPER, True)
    label(d, 580, 42, f"0{index + 1}   {title}", 25, PAPER, True)
    d.line((28, 84, 1635, 84), RULE, 2)
    label(d, 28, 116, f"{split.upper()}   {group:04d}      ·      原始 RGB 输入      ·      640 × 360   /   15 Hz", 20, GRAY)
    label(d, 1636, 116, f"上排为完整画面，下排为各组相同区域的局部图   {zoom / .6:.1f}×", 20, GRAY, right=True)
    limit = max(5, math.ceil(error.max() / 5) * 5)
    for x, (arm, name), color, values in zip(X, NAMES.items(), COLORS, error):
        label(d, x, 175, f"{arm}   {name}", 24, color, True)
        label(d, x, 677, "当前偏差", 19, GRAY)
        label(d, x, 722, f"全段平均   {values.mean():.1f} px", 19)
        label(d, x + W, 722, f"终点   {values[-1]:.1f} px", 19, GRAY, right=True)
        d.rectangle((x, 751, x + W - 1, 837), fill="#1d2e42")
        d.line((x, 794, x + W - 1, 794), fill=RULE)
        d.line([(x + (W - 1) * i / (len(values) - 1), 834 - 79 * p / limit)
                for i, p in enumerate(values)], color, 2)
    label(d, 28, 895, "白色十字为仿真真值，彩色圆点为落脚点预测。两者只在回放时标出。", 20, GRAY)
    label(d, 1636, 895, f"逐帧误差曲线   0 – {limit} px   ·   竖线标记当前帧", 20, GRAY, right=True)
    return page


def frames(out, index, record):
    split, group, kind, title, speed = CASES[index]
    file = Path(split) / f"group_{group:04d}.npz"
    with np.load(ROOT / "data_h" / file) as z:
        truth = z["xy"].astype(np.float64)
        anchor = z["anchor"][1:]
        outside = np.any((anchor < 0.) | (anchor > [639., 359.]), axis=1)
        n = len(truth) - 1
        if n != (1800 if kind == "sleep" else 96) or str(z["kind"]) != kind or int(z["fps"]) != FPS:
            raise ValueError(f"Scene metadata mismatch in {file}")
        # Copy only the frames used for display, including the final step.
        rgb = z["rgb"][speed::speed].copy()
        if rgb.shape != (n // speed, 360, 640, 3):
            raise ValueError(f"Frame count mismatch in {file}")
    with np.load(out / "pred" / file) as data, np.load(ROOT / "memory_20261228" / "pred" / file) as h:
        points, valid = load_estimates(data, truth, h["H3"])
    truth = truth[1:]
    error = np.linalg.norm(points - truth, axis=-1)
    scale, origins = crop_plan(points, truth)
    page = template(index, error, scale)
    record.update(split=split, group=group, kind=kind, title=title, speed=speed, steps=n,
                  origin_outside_steps=int(outside.sum()),
                  mean_px=dict(zip(NAMES, error.mean(1).tolist())),
                  endpoint_px=dict(zip(NAMES, error[:, -1].tolist())),
                  invalid=dict(zip(NAMES, (~valid).sum(1).tolist())))
    for tick, raw in zip(range(speed, n + 1, speed), rgb):
        t = tick - 1
        image = page.copy()
        d = ImageDraw.Draw(image)
        label(d, 1636, 42, f"{tick / FPS:.1f} s   /   {n / FPS:.1f} s     ·     {speed}×", 22, right=True)
        label(d, 752, 116, "出生点已出画" if outside[t] else "出生点在画面内", 20,
              COLORS[1] if outside[t] else GRAY)
        small = Image.fromarray(cv2.resize(raw, (W, 216), interpolation=cv2.INTER_AREA))
        transform = np.column_stack((np.eye(2) * scale, origins[t]))
        crop = Image.fromarray(cv2.warpAffine(raw, transform, (W, 216), flags=cv2.INTER_CUBIC,
                                              borderMode=cv2.BORDER_REPLICATE))
        for i, (x, color) in enumerate(zip(X, COLORS)):
            for tile, y, factor, offset in ((small.copy(), 206, .6, -.2), (crop.copy(), 434, scale, origins[t])):
                mark(tile, factor * points[i, t] + offset, factor * truth[t] + offset, color)
                image.paste(tile, (x, y))
            flag = "" if valid[i, t] else "判为无效    "
            if np.any((points[i, t] < 0.) | (points[i, t] > [639., 359.])):
                flag = "预测出画    "
            label(d, x + W, 677, f"{flag}{error[i, t]:.1f} px", 23, color, True, True)
            at = x + (W - 1) * t / (n - 1)
            d.line((at, 748, at, 840), PAPER, 2)
        d.rectangle((28, 862, 1635, 865), fill=RULE)
        d.rectangle((28, 862, 28 + 1607 * tick / n, 865), fill=PAPER)
        yield tick, image


def verify(movie, count):
    video = cv2.VideoCapture(str(movie))
    checked = 0
    try:
        if abs(video.get(cv2.CAP_PROP_FPS) - FPS) > .001:
            raise ValueError("Unexpected frame rate")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame.shape[:2] != SIZE[::-1]:
                raise ValueError("Unexpected frame size")
            checked += 1
    finally:
        video.release()
    if checked != count or count != 564:
        raise ValueError(f"Expected 564 frames, sent {count}, decoded {checked}")
    return checked


def render(out, ffmpeg):
    movie = out / "comparison.mp4"
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    count, samples = 0, []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for index in range(len(CASES)):
            record = dict(first_video_frame=count)
            for tick, image in frames(out, index, record):
                if index == 1 and tick == 96:
                    image.save(out / "comparison.png")
                proc.stdin.write(image.tobytes())
                count += 1
            samples.append(record)
            print(f"Rendered {record['split']} group {record['group']}", flush=True)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    decoded = verify(movie, count)
    summary = dict(size=SIZE, fps=FPS, frames=count, decoded=decoded, samples=samples, arms=NAMES,
                   selection="Same fixed scenes as J5. Nearest H3 median short mean per category, nearest median "
                             "120 s sleep endpoint and worst H3 mean among exits. No K scores used.",
                   post_click_only=True, score_every_step=True, poster="test group 35 step 96")
    (out / "comparison.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
                                         encoding="utf-8")
    print(f"Verified {decoded} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                        shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render(args.out, args.ffmpeg)
