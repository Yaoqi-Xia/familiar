"""Replay six 007-M5 alternatives on feasible routes with an in-frame spawn."""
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


OUT = ui.ROOT / "view_m5"
ARMS = {"A": "M0 基线", "B": "逐帧透视", "C": "融合透视",
        "D": "逐帧透视＋单点", "F": "逐帧透视＋多点", "G": "多点整帧对齐"}
COLORS = (*ui.COLORS, "#ff98b4")
SPAWN = "#ff7418"
W, H = 258, ui.H
X = tuple(28 + (W+12)*i for i in range(len(ARMS)))
POSTER = ("test", 104, 96)
# Locked using archived 007-M M0 only. Filter by complete visibility and feasibility,
# then kind and duration. Choose the nearest mean to the median, lower index on ties.
# Columns after playback speed give the candidate count and median in original pixels.
CASES = (
    ("test", 91, "visible", "普通移动", 96, 1, 33, 4.267090),
    ("test", 92, "visible", "四个身长内", 96, 1, 11, 2.996778),
    ("test", 104, "far", "远行", 96, 1, 34, 9.526401),
    ("test", 93, "matched", "偏心出生", 96, 1, 18, 2.382897),
    ("test", 49, "weak", "弱纹理桌面", 96, 1, 16, 3.399637),
    ("test", 85, "loop", "短程回环", 96, 1, 23, 3.932776),
    ("long", 33, "sleep", "原地静止", 1800, 10, 6, 5.488235),
    ("long", 23, "loop", "长程回环", 900, 5, 5, 6.214219),
)


def check_route(spawn, target, safe):
    if not np.all(safe):
        raise ValueError("Infeasible virtual route")
    for name, xy in (("spawn", spawn), ("target", target)):
        if xy.shape != target.shape or not np.all((xy >= 0.) & (xy <= [639., 359.])):
            raise ValueError(f"Invalid or off-screen {name}")


def read_predictions(data, old, seed, target):
    """Read only the displayed estimates. All rings use the original M0 diameter."""
    if int(data["seed"]) != seed or int(old["seed"]) != seed:
        raise ValueError("Seed mismatch")
    points = np.stack([data[key] for key in ARMS]).astype(float)
    size = old["M0_size"].astype(float)
    if points.shape != (len(ARMS), *target.shape) or not np.isfinite(points).all():
        raise ValueError("Expected finite click-inclusive positions")
    if size.shape != (len(target),) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Invalid M0 diameters")
    np.testing.assert_allclose(points[:, 0], np.tile(target[0], (len(ARMS), 1)), atol=.005, rtol=0)
    np.testing.assert_allclose(points[0], old["M0"], atol=.005, rtol=0)
    accepted = {key: data[key+"_accept"] for key in "DFG"}
    for key, mask in accepted.items():
        if mask.shape != (len(target)-1,) or mask.dtype != bool:
            raise ValueError(f"Invalid post-click decisions for {key}")
    return points, size[1:], accepted


def mark_spawn(image, spawn):
    """The simulator spawn and moving target can coincide. Leave the center open."""
    x, y = spawn
    path = [(x, y-17), (x+17, y), (x, y+17), (x-17, y), (x, y-17)]
    draw = ImageDraw.Draw(image)
    for color, width in ((ui.INK, 7), (SPAWN, 4)):
        draw.line(path, color, width=width, joint="curve")


def template(index, error, desk, jumps, accepted, scale):
    split, group, _, title, *_ = CASES[index]
    page = Image.new("RGB", ui.SIZE, ui.INK)
    draw = ImageDraw.Draw(page)
    label = ui.label
    label(draw, 28, 40, "007M5   /   出生点全程在画内", 28, ui.PAPER, True)
    label(draw, 475, 40, f"{index+1:02d}    {title}", 26, ui.PAPER, True)
    label(draw, 838, 40, f"{split.upper()}   {group:04d}", 21, ui.GRAY)
    draw.line((28, 80, 1636, 80), ui.RULE, 2)
    label(draw, 705, 120, "定位方法", 20, ui.GRAY)
    for x, title in ((1070, "当前误差"), (1200, "全程均值"), (1320, "桌面均值"),
                     (1435, "≤ 0.5 L"), (1540, "通过率"), (1636, "本帧")):
        label(draw, x, 120, title, 20, ui.GRAY, right=True)
    limit = max(5, int(np.ceil(error.max()/5))*5)
    for i, (key, name) in enumerate(ARMS.items()):
        x, y, color = X[i], 171 + 49*i, COLORS[i]
        draw.line((705, y-25, 1636, y-25), ui.RULE)
        label(draw, 705, y, key, 22, color, True)
        label(draw, 747, y, name, 21)
        label(draw, 1200, y, ui.metric(error[i].mean()), 21, right=True)
        label(draw, 1320, y, ui.metric(desk[i].mean(), "L"), 21, right=True)
        label(draw, 1435, y, f"{(desk[i] <= .5).mean():.1%}", 20, right=True)
        rate = f"{accepted[key].mean():.1%}" if key in accepted else "—"
        label(draw, 1540, y, rate, 20, right=True)
        label(draw, x, 517, f"{key}   {name}", 21, color, True)
        draw.rectangle((x, 751, x+W-1, 822), fill="#1d2e42")
        at = np.linspace(x, x+W-1, error.shape[1])
        draw.line(list(zip(at, 819 - 64*error[i]/limit)), color, 2)
        for pos in at[jumps[i]]:
            draw.line((pos, 751, pos, 761), "#ff636b", 3)
    mark_spawn(page, (48, 860))
    label(draw, 78, 860, "仿真出生点", 20, SPAWN)
    ui.mark(page, (225, 860))
    label(draw, 248, 860, "仿真目标", 20)
    label(draw, 392, 860, "彩点为预测，彩圈直径统一取 M0 估计的一个身长（1 L）。", 20)
    label(draw, 28, 900, "D、F 要求匹配和投影都通过。G 只检查与 F 共用的固定多点匹配。红刻度表示单步位移误差超过 20 px。", 19, ui.GRAY)
    label(draw, 1636, 860, f"各组同一裁剪区域   ·   原图的 {scale:.1f}×", 20, ui.GRAY, right=True)
    label(draw, 1636, 900, f"全帧位置误差曲线   0 – {limit} px   ·   竖线为当前帧", 19, ui.GRAY, right=True)
    return page


def frames(out, index, sample):
    split, group, kind, title, n, speed, count, median = CASES[index]
    file = Path(split) / f"group_{group:04d}.npz"
    with np.load(ui.ROOT / "data_h" / file) as src:
        if str(src["kind"]) != kind or len(src["actions"]) != n or int(src["fps"]) != ui.FPS:
            raise ValueError(f"Unexpected camera metadata in {file}")
        h, world, seed = src["H"], src["world"], int(src["seed"])
        labels = geo.labels(h, world, False)
        target = labels["virtual"]
        spawn = src["anchor"].astype(float)
        np.testing.assert_allclose(spawn, geo.project(h, world[0]), atol=.001, rtol=0)
        travel = geo.norm(world[1:] - world[0]) / (.01*geo.NOMINAL)
        rgb = src["rgb"][speed::speed].copy()
        if rgb.shape != (n//speed, 360, 640, 3):
            raise ValueError(f"Unexpected frame count in {file}")
    with np.load(ui.OLD / "clearance" / file) as audit:
        np.testing.assert_allclose(target, audit["virtual"], atol=.001, rtol=0)
        check_route(spawn, target, audit["safe"])
    with np.load(out / "pred" / file) as data, np.load(ui.ROOT / "local_m" / "pred" / file) as old:
        points, size, accepted = read_predictions(data, old, seed, target)
    delta = points - target
    error = geo.norm(delta[:, 1:])
    jumps = geo.norm(np.diff(delta, axis=1)) > 20.
    inv = np.linalg.inv(h[1:])
    desk = geo.norm(geo.project(inv, points[:, 1:]) - geo.project(inv, target[1:])) / labels["length_m"]
    diameters = np.vstack([np.broadcast_to(size, error.shape), labels["virtual_size"][1:]])
    scale, offsets = ui.crop_plan(points[:, 1:], target[1:], diameters)
    # Fit the 007-L crop into six narrower tiles without changing aspect ratio.
    ratio = (W-1)/(ui.W-1)
    scale, offsets = scale*ratio, offsets*ratio + [0., (H-1)*(1-ratio)/2]
    page = template(index, error, desk, jumps, accepted, scale)
    sample.update(split=split, group=group, seed=seed, kind=kind, title=title, speed=speed, steps=n,
                  candidates=count, median_m0_px=median, scale=float(scale),
                  max_distance_l=float(travel.max()), product=bool(travel.max() <= 4.+1.e-5),
                  initial_offset_px=float(geo.norm(spawn[0]-geo.CENTER)),
                  mean_px=dict(zip(ARMS, error.mean(1).tolist())),
                  end_px=dict(zip(ARMS, error[:, -1].tolist())),
                  mean_l=dict(zip(ARMS, desk.mean(1).tolist())),
                  half_l=dict(zip(ARMS, (desk <= .5).mean(1).tolist())),
                  jumps20=dict(zip(ARMS, jumps.sum(1).tolist())),
                  accepted={a: int(v.sum()) for a, v in accepted.items()})
    for tick, raw in zip(range(speed, n+1, speed), rgb, strict=True):
        t = tick-1
        image = page.copy()
        draw = ImageDraw.Draw(image)
        full = Image.fromarray(raw)
        mark_spawn(full, spawn[tick])
        ui.mark(full, target[tick])
        image.paste(full, (28, 106))
        ui.label(draw, 1636, 40, f"{tick/ui.FPS:.1f} s   /   {n/ui.FPS:.1f} s     ·     {speed}×",
                 23, right=True)
        ui.label(draw, 705, 464, f"距出生点   {travel[t]:.2f} L", 20, ui.PAPER)
        ui.label(draw, 1020, 464, f"全程最远   {travel.max():.2f} L", 20, ui.GRAY)
        ui.label(draw, 1636, 464, f"初始偏心   {sample['initial_offset_px']:.0f} px",
                 20, ui.GRAY, right=True)
        mat = np.column_stack([np.eye(2)*scale, offsets[t]])
        crop = Image.fromarray(cv2.warpAffine(raw, mat, (W, H), flags=cv2.INTER_CUBIC))
        for i, key in enumerate(ARMS):
            x, y, color = X[i], 171 + 49*i, COLORS[i]
            ui.label(draw, 1070, y, ui.metric(error[i, t]), 22, color, True, True)
            state = ("通过" if accepted[key][t] else "未通过") if key in accepted else "—"
            ui.label(draw, 1636, y, state, 19, color if state == "通过" else ui.GRAY, right=True)
            tile = crop.copy()
            p = points[i, tick]*scale + offsets[t]
            ui.mark(tile, target[tick]*scale + offsets[t], p, size[t]*scale, color)
            if (p < 0).any() or (p > [W-1, H-1]).any():
                ImageDraw.Draw(tile).rectangle((0, 0, 110, 35), fill=ui.INK)
                ui.label(ImageDraw.Draw(tile), 8, 18, "预测出框", 18, color)
            image.paste(tile, (x, 542))
            at = x + (W-1)*t/(n-1)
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
    expected = sum(case[4]//case[5] for case in CASES)
    if count != decoded or decoded != expected:
        raise ValueError(f"Expected {expected} frames, wrote {count}, decoded {decoded}")
    meta = dict(size=ui.SIZE, fps=ui.FPS, frames=count, decoded=decoded, samples=samples, arms=ARMS,
                selection="Locked before M5. Require feasible route and in-frame spawn and target. "
                          "Nearest archived M0 mean to the median by kind and duration, lower index "
                          "on ties. Case 2 adds peak distance <=4 L. Case 4 requires >=64 px initial offset.",
                ring_source="007-M M0_size", post_click_only=True, score_every_step=True, poster=POSTER)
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
