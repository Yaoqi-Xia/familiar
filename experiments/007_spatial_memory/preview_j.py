"""Make the J1 three-view film or the J5 locked H3/C/D evaluation film."""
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
    from . import views_j
else:
    import views_j


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
OUT = ROOT / "composite_j"
FPS, SIZE = 15, (1632, 870)
PAPER, INK, GRAY, RULE = "#f6f8fa", "#101b27", "#b7c5d2", "#314354"
COLORS = ("#93bdfd", "#5bdfc5", "#f6c87b")
PANEL_X = (24, 560, 1096)
TITLES = {"visible": "双向运动", "hold": "宠物停步", "loop": "往返原点",
          "sleep": "静止 120 秒", "exit": "出生点出画", "stress": "出画压力样本"}


def path(folder, split, i):
    return folder / split / f"group_{i:04d}.npz"


def read_h3(split, i):
    with np.load(path(ROOT/"memory_20261228"/"pred", split, i)) as z:
        return z["H3"][1:], z["H3_valid"][1:].astype(bool)


def select(comparison):
    """Keep samples independent of J predictions. Skip the one placement frame."""
    if not comparison:
        return [dict(split="val", group=i, case=k, speed=1)
                for i, k in ((24, "visible"), (13, "hold"), (0, "exit"), (21, "loop"))]
    rows = {k: [] for k in ("visible", "exit", "loop", "sleep")}
    for split, count in (("test", 256), ("long", 48)):
        for i in range(count):
            with np.load(path(ROOT/"data_h", split, i)) as z:
                kind = str(z["kind"])
                if kind not in rows or (split == "long" and (kind != "sleep" or len(z["xy"]) != 1801)):
                    continue
                truth = z["xy"][1:]
            pred, _ = read_h3(split, i)
            error = np.linalg.norm(pred.astype(float)-truth, axis=-1)
            score = float(error[-1] if kind == "sleep" else error.mean())
            rows[kind].append((score, i, split))
    clips = []
    for kind, group in (*rows.items(), ("stress", rows["exit"])):
        median = float(np.median([s for s, *_ in group]))
        if kind == "stress":
            score, i, split = min(group, key=lambda row: (-row[0], row[1]))
        else:
            score, i, split = min(group, key=lambda row: (round(abs(row[0]-median), 9), row[1]))
        clips.append(dict(split=split, group=i, case=kind, candidates=len(group),
                          median=median, selected_score=score, speed=10 if kind == "sleep" else 1))
    return clips


@lru_cache(None)
def font(size, bold):
    names = (("msyhbd.ttc", "NotoSansCJK-Bold.ttc") if bold
             else ("msyh.ttc", "NotoSansCJK-Regular.ttc"))
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK for the Chinese captions")


def text(draw, x, y, label, size=21, color=PAPER, bold=False, anchor="lm"):
    draw.text((x, y), label, font=font(size, bold), fill=color, anchor=anchor)


def cropped(rgb, midpoint, scale, point=None, truth=None, color=None):
    """Use identical crop coordinates in the three panels, never a target-aligned crop per arm."""
    dst = np.array([512, 228])
    half = dst/(2*scale)
    center = np.clip(midpoint, half, [640, 360]-half)
    origin = .5*(dst-1)-scale*center
    mat = np.float32([[scale, 0, origin[0]], [0, scale, origin[1]]])
    crop = cv2.warpAffine(rgb, mat, tuple(dst), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    image = Image.fromarray(crop)
    if point is not None:
        mark(image, point*scale+origin, truth*scale+origin, color)
    return image


def mark(image, pred, target, color):
    """Draw scoring annotations after camera capture and inference."""
    d = ImageDraw.Draw(image)
    u, v = map(float, target)
    x, y = map(float, pred)
    if np.linalg.norm(pred-target) > 10:
        d.line([(u, v), (x, y)], INK, 5)
        d.line([(u, v), (x, y)], color, 2)
    d.ellipse((x-7, y-7, x+7, y+7), fill=color, outline=INK, width=2)
    for a, b in ((0, 1), (1, 0)):
        ends = [(u-10*a, v-10*b), (u+10*a, v+10*b)]
        d.line(ends, INK, 6)
        d.line(ends, PAPER, 3)


def base(clip, compare, curves):
    bg = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(bg)
    lines = (("H3  原始模型", "J3-C  合成 RGB", "J3-D  合成 RGB + Body Token") if compare
             else ("摄像头原图", "模型输入", "用户画面"))
    title = "落脚点对照" if compare else "逻辑球体与显示角色"
    tag = "J5" if compare else "J1"
    text(d, 24, 37, f"007{tag}   /   {title}", 28, PAPER, True)
    label = f"{clip['split'].upper()}   {clip['group']:04d}     ·     {TITLES[clip['case']]}"
    text(d, 560, 37, label, 23, GRAY)
    d.line((24, 76, 1608, 76), fill=RULE, width=2)
    for i, (x, color, name) in enumerate(zip(PANEL_X, COLORS, lines)):
        text(d, x, 112, name, 23, color, True)
        if compare:
            e = curves[i]
            hi = max(5., max(np.max(curve) for curve in curves))
            d.rectangle((x, 707, x+511, 778), fill="#192939")
            d.line([(x+511*k/(len(e)-1), 775-65*float(p)/hi) for k, p in enumerate(e)], color, 2)
        else:
            notes = ("环境跟踪只读取原图", "红球底部对齐几何估计的落脚点", "调试角色跟随网络修正后的落脚点")
            text(d, x, 730, notes[i], 21, PAPER)
    if compare:
        text(d, 24, 831, "彩色圆点为模型预测，白色十字为仿真真值。曲线显示同一像素量程内的逐帧误差。", 20, GRAY)
    else:
        text(d, 24, 831, "冻结 H3 权重回放   ·   下排为同一区域的放大图   ·   角色皮肤只参与显示", 20, GRAY)
    return bg


def frames(out, clip, compare):
    split, i = clip["split"], clip["group"]
    with np.load(path(ROOT/"data_h", split, i)) as z:
        if str(z["kind"]) != ("exit" if clip["case"] == "stress" else clip["case"]):
            raise ValueError("Scene category changed")
        rgb, truth, actions, anchor = z["rgb"][1:], z["xy"][1:], z["actions"], z["anchor"][1:]
        if int(z["fps"]) != FPS or rgb.shape != (len(actions), 360, 640, 3):
            raise ValueError("Unexpected scene size or frame rate")
    if compare:
        h3, hvalid = read_h3(split, i)
        estimates, valid = [h3], [hvalid]
        for arm in ("C", "D"):
            with np.load(path(out/"eval"/arm, split, i)) as z:
                estimates.append(z["xy"])
                valid.append(z["valid"].astype(bool))
        methods = ["H3", "C", "D"]
    else:
        with np.load(path(out/"frozen"/"C", split, i)) as z:
            points, diam = z["foot"], z["diameter"]
            estimates, valid = [z["xy"]], [z["valid"].astype(bool)]
        methods = ["frozen_C"]
    for xy, ok in zip(estimates, valid):
        if xy.shape != truth.shape or not np.isfinite(xy).all() or len(ok) != len(truth):
            raise ValueError("Misaligned predictions")
    errors = [np.linalg.norm(xy-truth, axis=-1) for xy in estimates]
    clip["mean_px"] = {key: float(e.mean()) for key, e in zip(methods, errors)}
    clip["endpoint_px"] = {key: float(e[-1]) for key, e in zip(methods, errors)}
    clip["invalid"] = {key: int((~m).sum()) for key, m in zip(methods, valid)}
    template = base(clip, compare, errors)
    n = len(truth)
    if compare:
        pack = np.stack([truth, *estimates])
        center = (pack.min(0)+pack.max(0))*.5
        zoom = max(1., min(3., *(np.array([468, 180])/(np.ptp(pack, axis=0).max(0)+1))))
    for t in range(clip["speed"]-1, n, clip["speed"]):
        page = template.copy()
        d = ImageDraw.Draw(page)
        text(d, 1608, 37, f"{(t+1)/FPS:.1f} s   /   {n/FPS:.1f} s     ·     {clip['speed']}×",
             22, PAPER, False, "rm")
        if compare:
            for j, (x, color, xy, ok, e) in enumerate(zip(PANEL_X, COLORS, estimates, valid, errors)):
                image = Image.fromarray(cv2.resize(rgb[t], (512, 288), interpolation=cv2.INTER_AREA))
                mark(image, (xy[t]+.5)*.8-.5, (truth[t]+.5)*.8-.5, color)
                page.paste(image, (x, 144))
                page.paste(cropped(rgb[t], center[t], zoom, xy[t], truth[t], color), (x, 448))
                suffix = "" if ok[t] else "低可靠  "
                text(d, x+512, 112, f"{suffix}{e[t]:.1f} px", 19, PAPER, False, "rm")
                at = x+511*t/(n-1)
                d.line((at, 703, at, 782), PAPER, 2)
        else:
            result = dict(foot=points[t], xy=estimates[0][t], diameter=diam[t])
            tiles = views_j.views(rgb[t], "C", result, None, t+1, actions[t])
            mid = (points[t]+result["xy"])*.5 - [0., .65*diam[t]]
            for x, tile in zip(PANEL_X, tiles):
                small = cv2.resize(tile, (512, 288), interpolation=cv2.INTER_AREA)
                page.paste(Image.fromarray(small), (x, 144))
                page.paste(cropped(tile, mid, 3.), (x, 448))
            start = np.isfinite(anchor[t]).all() and (anchor[t] >= 0).all() and (anchor[t] < [640, 360]).all()
            text(d, 24, 766, "出生点在画面内" if start else "出生点已出画", 20, COLORS[0])
            text(d, 560, 766, f"直径 {diam[t]:.1f} px", 20, COLORS[1])
            status = "" if valid[0][t] else "    ·    低可靠"
            text(d, 1096, 766, f"落脚点误差 {errors[0][t]:.1f} px{status}", 20, COLORS[2])
        d.rectangle((24, 801, 1608, 804), fill=RULE)
        d.rectangle((24, 801, 24+1584*(t+1)/n, 804), fill=COLORS[1])
        text(d, 1608, 831, f"640 × 360   /   {FPS} Hz", 19, GRAY, False, "rm")
        yield t+1, page


def render(out, compare, ffmpeg):
    if compare:
        for arm in ("C", "D"):
            lock = json.loads((out/"models"/arm/"lock.json").read_text(encoding="utf-8"))
            if lock["arm"] != arm:
                raise ValueError("Unexpected model lock")
    stem = "comparison" if compare else "three_views"
    cases = select(compare)
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out/f"{stem}.mp4")]
    count = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for case in cases:
            case["first_video_frame"] = count
            print("Rendering", case, flush=True)
            for tick, image in frames(out, case, compare):
                if case["case"] == ("exit" if compare else "visible") and tick == (96 if compare else 48):
                    image.save(out/f"{stem}.png")
                proc.stdin.write(image.tobytes())
                count += 1
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    # Decode every encoded frame to verify playback and prevent truncated files.
    movie = cv2.VideoCapture(str(out/f"{stem}.mp4"))
    checked = 0
    while True:
        ok, image = movie.read()
        if not ok:
            break
        if image.shape[:2] != SIZE[::-1]:
            raise ValueError("Unexpected decoded frame size")
        checked += 1
    movie.release()
    if checked != count:
        raise ValueError(f"Decoded {checked} of {count} frames")
    selection = ("Nearest original H3 median mean error in each short category, nearest median endpoint "
                 "for 120-second sleep and one worst original H3 departure. Lower group number breaks ties."
                 if compare else "First validation group per category. H3 frozen. User view is debug art.")
    summary = dict(size=SIZE, fps=FPS, frames=count, decoded=checked, samples=cases, selection=selection,
                   post_click_only=True, score_every_step=True, poster="Exit step 96" if compare else "Visible step 48")
    (out/f"{stem}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Verified frames", checked, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--comparison", action="store_true", help="Make the locked J5 comparison.")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BINARY") or
                        shutil.which("ffmpeg") or "ffmpeg")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render(args.out, args.comparison, args.ffmpeg)
