"""Replay fixed 007-M local matching alternatives on the common virtual desk routes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import preview_l as ui, scale_i as geo
else:
    import preview_l as ui
    import scale_i as geo


OUT = ui.ROOT / "local_m"
CASES = (*ui.CASES, ("long", 20, "sleep", "静止 · 重复点纹理", 900, 5))
ARMS = {"M0": "M0", "B": "M2-B", "C": "M2-C", "R": "M3-B", "D": "M3-C"}
NAMES = ("基础投影", "首帧 E3", "首帧严格", "近帧严格", "双帧严格")
JUMP = "#ff636b"
POSTER = ("test", 71, 96)


def read_predictions(data, target):
    """Positions include the click. Decisions describe the subsequent steps only."""
    n = len(target) - 1
    points = np.stack([data[key] for key in ARMS]).astype(float)
    size = data["M0_size"].astype(float)
    if points.shape != (len(ARMS), n+1, 2) or not np.isfinite(points).all():
        raise ValueError("Expected finite click-inclusive 2D positions")
    if size.shape != (n+1,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Expected positive click-inclusive shared diameters")
    np.testing.assert_allclose(points[:, 0], np.tile(target[0], (len(ARMS), 1)), atol=.005, rtol=0)
    decisions = {}
    for key in ARMS:
        if key == "M0":
            continue
        keep, ref = data[key+"_accept"], data[key+"_ref"]
        if keep.shape != (n,) or keep.dtype != bool or ref.shape != (n,) or ref.dtype.kind not in "iu":
            raise ValueError(f"Invalid decision arrays for {key}")
        if np.any(keep & ((ref < 0) | (ref >= np.arange(1, n+1)))):
            raise ValueError(f"Accepted reference is not a past frame for {key}")
        decisions[key] = np.where(keep, ref.astype(int), -1)
    return points, size[1:], decisions


def measurements(points, target, inv, length_m):
    """Measure jumps before any temporal subsampling, including the first move."""
    offset = points - target
    error = geo.norm(offset[:, 1:])
    jumps = geo.norm(np.diff(offset, axis=1)) > 20.
    desk = geo.norm(geo.project(inv, points[:, 1:]) - geo.project(inv, target[1:])) / length_m
    return error, jumps, desk


def template(index, error, jumps, desk, decisions, scale):
    split, group, _, title, _, _ = CASES[index]
    image = Image.new("RGB", ui.SIZE, ui.INK)
    draw = ImageDraw.Draw(image)
    label = ui.label
    label(draw, 28, 40, "007M   /   局部匹配", 30, ui.PAPER, True)
    label(draw, 448, 40, f"{index+1:02d}    {title}", 26, ui.PAPER, True)
    label(draw, 838, 40, f"{split.upper()}   {group:04d}", 21, ui.GRAY)
    draw.line((28, 80, 1636, 80), ui.RULE, 2)
    label(draw, 705, 124, "参考帧与匹配方式", 20, ui.GRAY)
    for x, title in ((1080, "当前误差"), (1210, "全程均值"), (1330, "桌面均值"),
                     (1430, "采纳率"), (1515, "突跳"), (1636, "本帧采纳")):
        label(draw, x, 124, title, 20, ui.GRAY, right=True)
    limit = max(5, int(np.ceil(error.max() / 5))*5)
    for i, (key, arm) in enumerate(ARMS.items()):
        x, y, color = ui.X[i], 183 + 60*i, ui.COLORS[i]
        draw.line((705, y-30, 1636, y-30), ui.RULE)
        label(draw, 705, y, arm, 22, color, True)
        label(draw, 787, y, NAMES[i])
        label(draw, 1210, y, ui.metric(error[i].mean()), 21, right=True)
        label(draw, 1330, y, ui.metric(desk[i].mean(), "L"), 21, right=True)
        rate = f"{(decisions[key] >= 0).mean():.1%}" if key in decisions else "—"
        label(draw, 1430, y, rate, 20, right=True)
        label(draw, 1515, y, str(jumps[i].sum()), 21, JUMP if jumps[i].any() else ui.PAPER, right=True)
        label(draw, x, 517, f"{arm}   {NAMES[i]}", 22, color, True)
        draw.rectangle((x, 751, x+ui.W-1, 822), fill="#1d2e42")
        coords = np.linspace(x, x+ui.W-1, error.shape[1])
        draw.line(list(zip(coords, 819 - 64*error[i]/limit)), color, 2)
        for at in coords[jumps[i]]:
            draw.line((at, 751, at, 761), JUMP, 3)
    label(draw, 28, 860, "白十字为目标，彩点为预测，彩圈直径为一个身长（1 L）。M3-C 先试首帧，未通过再试近帧。", 20)
    label(draw, 28, 901, "M0 不用 Agent Token 和末端纠偏。M2-C 同 M3-A。红刻度表示单步位移误差超过 20 px。", 19, ui.GRAY)
    label(draw, 1636, 860, f"各组同一裁剪区域   ·   原图的 {scale:.1f}×", 20, ui.GRAY, right=True)
    label(draw, 1636, 901, f"全帧位置误差曲线   0 – {limit} px   ·   竖线为当前帧", 19, ui.GRAY, right=True)
    return image


def frames(out, index, sample):
    split, group, kind, title, n, speed = CASES[index]
    file = Path(split) / f"group_{group:04d}.npz"
    with np.load(ui.OLD / "clearance" / file) as audit:
        if not audit["safe"].all():
            raise ValueError(f"Infeasible virtual route {file}")
        virtual = audit["virtual"]
    with np.load(ui.ROOT / "data_h" / file) as src:
        if str(src["kind"]) != kind or len(src["actions"]) != n or int(src["fps"]) != ui.FPS:
            raise ValueError(f"Unexpected camera metadata in {file}")
        h = src["H"]
        labels = geo.labels(h, src["world"], False)
        target = labels["virtual"]
        np.testing.assert_allclose(target, virtual, atol=.001, rtol=0)
        travel = geo.norm(src["actions"].astype(float).cumsum(0)) / geo.NOMINAL
        anchor = src["anchor"][1:]
        outside = np.any((anchor < 0.) | (anchor > [639., 359.]), axis=1)
        rgb = src["rgb"][speed::speed].copy()
        if rgb.shape != (n//speed, 360, 640, 3):
            raise ValueError(f"Unexpected frame count in {file}")
    with np.load(out / "pred" / file) as data:
        points, size, decisions = read_predictions(data, target)
    error, jumps, desk = measurements(points, target, np.linalg.inv(h[1:]), labels["length_m"])
    diameters = np.vstack([np.broadcast_to(size, error.shape), labels["virtual_size"][1:]])
    scale, offsets = ui.crop_plan(points[:, 1:], target[1:], diameters)
    page = template(index, error, jumps, desk, decisions, scale)
    sample.update(split=split, group=group, kind=kind, title=title, speed=speed, steps=n,
                  origin_outside_steps=int(outside.sum()), scale=float(scale),
                  mean_px=dict(zip(ARMS, error.mean(1).tolist())),
                  endpoint_px=dict(zip(ARMS, error[:, -1].tolist())),
                  mean_L=dict(zip(ARMS, desk.mean(1).tolist())),
                  jumps20=dict(zip(ARMS, jumps.sum(1).tolist())),
                  accepted={a: int((v >= 0).sum()) for a, v in decisions.items()},
                  accepted_first={a: int((v == 0).sum()) for a, v in decisions.items()})
    for tick, raw in zip(range(speed, n+1, speed), rgb, strict=True):
        t = tick-1
        image = page.copy()
        draw = ImageDraw.Draw(image)
        full = Image.fromarray(raw)
        ui.mark(full, target[tick])
        image.paste(full, (28, 106))
        ui.label(draw, 1636, 40, f"{tick/ui.FPS:.1f} s   /   {n/ui.FPS:.1f} s     ·     {speed}×",
                 23, right=True)
        ui.label(draw, 705, 475, "出生点已出画" if outside[t] else "出生点在画面内", 19,
                 ui.COLORS[0] if outside[t] else ui.GRAY)
        ui.label(draw, 1150, 475, f"第 {tick} 帧", 19, ui.GRAY)
        ui.label(draw, 1636, 475, f"距起点   {travel[t]:.2f} 个身长", 19, ui.GRAY, right=True)
        mat = np.column_stack([np.eye(2)*scale, offsets[t]])
        crop = Image.fromarray(cv2.warpAffine(raw, mat, (ui.W, ui.H), flags=cv2.INTER_CUBIC))
        for i, key in enumerate(ARMS):
            x, y, color = ui.X[i], 183 + 60*i, ui.COLORS[i]
            ui.label(draw, 1080, y, ui.metric(error[i, t]), 22, color, True, True)
            ref = decisions[key][t] if key in decisions else -1
            text = "首帧" if ref == 0 else f"第 {ref} 帧" if ref > 0 else "—"
            ui.label(draw, 1636, y, text, 19, color if ref >= 0 else ui.GRAY, right=True)
            tile = crop.copy()
            p = points[i, tick] * scale + offsets[t]
            ui.mark(tile, target[tick] * scale + offsets[t], p, size[t]*scale, color)
            if (p < 0).any() or (p > [ui.W-1, ui.H-1]).any():
                ImageDraw.Draw(tile).rectangle((0, 0, 110, 35), fill=ui.INK)
                ui.label(ImageDraw.Draw(tile), 8, 18, "预测出框", 18, color)
            image.paste(tile, (x, 542))
            at = x + (ui.W-1)*t/(n-1)
            draw.line((at, 749, at, 824), ui.PAPER, 2)
        yield tick, image


def render(out, ffmpeg):
    movie = out / "comparison.mp4"
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{ui.SIZE[0]}x{ui.SIZE[1]}", "-r", str(ui.FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    count, samples = 0, []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for index, case in enumerate(CASES):
            sample = dict(first_video_frame=count)
            for tick, image in frames(out, index, sample):
                if (*case[:2], tick) == POSTER:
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
        if abs(video.get(cv2.CAP_PROP_FPS)-ui.FPS) > .001:
            raise ValueError("Unexpected frame rate")
        while True:
            ok, image = video.read()
            if not ok:
                break
            if image.shape[:2] != ui.SIZE[::-1]:
                raise ValueError("Unexpected frame shape")
            decoded += 1
    finally:
        video.release()
    expected = sum(n//speed for *_, n, speed in CASES)
    if count != decoded or decoded != expected:
        raise ValueError(f"Expected {expected} frames, wrote {count}, decoded {decoded}")
    meta = dict(size=ui.SIZE, fps=ui.FPS, frames=count, decoded=decoded, samples=samples, arms=ARMS,
                selection="Six fixed 007-L routes followed by the known K3 dotted stress case.",
                post_click_only=True, score_every_step=True, poster=POSTER)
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
