"""007-M6 switch stress tests and long simulated routes, scored at native frame rate."""
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import preview_l as ui, preview_m5 as markers, score_m6 as score
else:
    import preview_l as ui
    import preview_m5 as markers
    import score_m6 as score


OUT = ui.ROOT / "smooth_m6"
ARMS = {"A": "M0 基线", "W": "多点直接切换", "D": "多点平滑校正"}
COLUMNS = [score.ARMS.index(a) for a in ARMS]
COLORS = ("#acd1fb", "#ffd477", "#77e4c3")
ALERT = "#ff747f"
X, W, H = (28, 570, 1112), 524, 206
SECTION = 10 * ui.FPS
POSTER = ("long", 41, 931)


@dataclass(frozen=True)
class Clip:
    split: str
    index: int
    title: str
    first: int  # one-based source step, inclusive
    last: int
    expected_jumps: int = 0
    candidates: int = 0
    median_a_px: float = 0.

    def ticks(self):
        """Subsample long clips or repeat every frame of a five-second excerpt."""
        length = self.last-self.first+1
        if length*2 == SECTION:
            return np.repeat(np.arange(self.first, self.last+1), 2)
        if length < SECTION or length % SECTION:
            raise ValueError(f"Unsupported ten-second playback interval in {self}")
        stride = length//SECTION
        return np.arange(self.first+stride-1, self.last+1, stride)


# Locked using the prior 007-M5 W archive, before viewing D. Densest 75-step
# windows by number of W displacement errors above 20 px, one per motion type.
# Prefer the window with the jump centroid nearest its center in case of ties.
STRESS = (Clip("long", 18, "静止时的切换", 787, 861, 9),
          Clip("long", 41, "回环时的切换", 910, 984, 13))


def representative(out, split, title, low, high):
    """Read A and route labels only. Groups may be sparse. Break ties by original ID."""
    candidates = []
    for path in sorted((out / "pred" / split).glob("group_*.npz")):
        with np.load(path) as data:
            if not all(data[k].all() for k in ("birth_inside", "inside", "safe")):
                continue
            peak = float(data["distance"].max())
            if not low+score.EPSILON_L < peak <= high+score.EPSILON_L:
                continue
            target = data["target"].astype(float)
            delta = data["A"].astype(float) - target
            value = float(ui.geo.norm(delta[1:]).mean())
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite A error in {path}")
            candidates.append((int(path.stem.split("_")[-1]), value, len(target)-1))
    if not candidates:
        return None
    median = float(np.median([v for _, v, _ in candidates]))
    idx, _, n = min(candidates, key=lambda r: (round(abs(r[1]-median), 10), r[0]))
    return Clip(split, idx, title, 1, n, candidates=len(candidates), median_a_px=median)


def select(out):
    clips = [*STRESS, representative(out, "r6", "限距 6 L", 4., 6.),
             representative(out, "r8", "限距 8 L", 6., 8.)]
    free = representative(out, "free", "不限半径", 8., np.inf)
    clips.append(free or representative(out, "free_visible", "不限半径 · 全身在画", 8., np.inf))
    if None in clips:
        raise ValueError(f"No feasible on-screen examples for all distance ranges: {clips}")
    return clips


def read(data, clip):
    row = score.measure(data, clip.index)
    if row is None or not row["safe"].all() or not row["inside"].all():
        raise ValueError(f"Replay requires a feasible on-screen route: {clip}")
    n = row["n"]
    size = score.array(data, "size", (n+1,))
    if np.any(size <= 0) or not (1 <= clip.first <= clip.last <= n):
        raise ValueError(f"Invalid diameter or interval for {clip}")
    segment = slice(clip.first-1, clip.last)
    px, step, units = (row[k][segment][:, COLUMNS].T for k in ("px", "step", "units"))
    if clip.expected_jumps and int((step[1] > 20.).sum()) != clip.expected_jumps:
        raise ValueError(f"W events no longer reproduce 007-M5: {clip}")
    target = data["target"].astype(float)
    inv = data["inv"].astype(float)
    spawn = ui.geo.project(np.linalg.inv(inv), ui.geo.project(inv[0], target[0]))
    accept = row["accept"]
    mask = np.r_[False, accept[:-1]]
    confirmed = score.array(data, "confirmed", (n,), True)
    return dict(n=n, seed=row["seed"], kind=row["kind"], px=px, step=step, units=units,
                spawn=spawn[1:][segment], target=target[1:][segment], size=size[1:][segment],
                xy=np.stack([data[k][1:][segment] for k in ARMS]).astype(float),
                distance=row["distance"][segment], accept=accept[segment], previous=mask[segment],
                confirmed=confirmed[segment], trusted=np.logical_or.accumulate(confirmed)[segment])


def camera(clip, row, ticks):
    """All new commands use the unchanged camera stream of the same long group."""
    with np.load(score.paths.source("long", clip.index)) as src:
        if int(src["fps"]) != ui.FPS or len(src["actions"]) != row["n"] or int(src["seed"]) != row["seed"]:
            raise ValueError(f"Unexpected long-camera metadata for {clip}")
        rgb = src["rgb"][ticks]
    if rgb.shape != (SECTION, 360, 640, 3):
        raise ValueError(f"Unexpected camera dimensions for {clip}")
    return rgb


def crop_plan(row):
    """Share scale and center across arms. Do not zoom far out to hide a bad miss."""
    pack = np.concatenate([row["xy"], row["target"][None]])
    half = np.array([W-1, H-1])/2
    extent = np.ptp(pack, axis=0) + row["size"][:, None]
    scale = float(np.clip(((2*half-28)/np.maximum(extent, 1.)).min(), 1.25, 5.))
    center = np.clip((pack.min(0)+pack.max(0))/2, half/scale, [639., 359.]-half/scale)
    margin = (half-17)/scale
    center = np.clip(center, row["target"]-margin, row["target"]+margin)
    return scale, half-scale*center


def template(number, clip, row, scale):
    page = Image.new("RGB", ui.SIZE, ui.INK)
    d, label = ImageDraw.Draw(page), ui.label
    label(d, 28, 40, "007M6   /   多点匹配与平滑", 28, ui.PAPER, True)
    label(d, 465, 40, f"{number:02d}    {clip.title}", 26, ui.PAPER, True)
    label(d, 818, 40, f"{clip.split.upper()}   {clip.index:04d}", 20, ui.GRAY)
    d.line((28, 80, 1636, 80), ui.RULE, 2)
    label(d, 705, 124, "定位方法", 20, ui.GRAY)
    for x, title in ((1045, "位置误差"), (1190, "单步误差"), (1344, "段内位置均值"),
                     (1500, "单步峰值"), (1636, "突跳次数")):
        label(d, x, 124, title, 20, ui.GRAY, right=True)
    limit = max(5, int(np.ceil(row["px"].max()/5))*5)
    for i, (key, title) in enumerate(ARMS.items()):
        x, y, color = X[i], 184+63*i, COLORS[i]
        px, step = row["px"][i], row["step"][i]
        d.line((705, y-31, 1636, y-31), ui.RULE)
        label(d, 705, y, key, 23, color, True)
        label(d, 746, y, title, 21)
        label(d, 1344, y, ui.metric(px.mean()), 22, right=True)
        label(d, 1500, y, ui.metric(step.max()), 22, right=True)
        jumps = step > 20.
        label(d, 1636, y, str(jumps.sum()), 22, ALERT if jumps.any() else ui.PAPER, True, True)
        label(d, x, 508, f"{key}   {title}", 23, color, True)
        d.rectangle((x, 749, x+W-1, 823), fill="#1d2e42")
        at = np.linspace(x, x+W-1, len(px))
        d.line(list(zip(at, 818-63*px/limit)), color, 2)
        for pos in at[jumps]:
            d.line((pos, 749, pos, 762), ALERT, 4)
    d.line((705, 341, 1636, 341), ui.RULE)
    if clip.expected_jumps:
        selection = "选段依据   /   旧长片中 W 突跳最密集的 5 秒"
    else:
        selection = f"选片依据   /   同档 {clip.candidates} 条可行在画轨迹中，A 均误差最接近中位数"
    label(d, 705, 452, selection, 19, ui.GRAY)
    markers.mark_spawn(page, (48, 860))
    label(d, 78, 860, "出生点", 20, markers.SPAWN)
    ui.mark(page, (180, 860))
    label(d, 204, 860, "仿真目标", 20)
    label(d, 340, 860, "彩点为预测，圆圈直径统一取 M0 估计的一个身长（1 L）。", 20)
    label(d, 28, 901, "红刻度表示单步位移误差超过 20 px。所有统计均按原视频逐帧计算。", 19, ui.GRAY)
    label(d, 1636, 860, f"各组同一裁剪区域   ·   原图的 {scale:.1f}×", 20, ui.GRAY, right=True)
    label(d, 1636, 901, f"位置误差曲线   0 – {limit} px   ·   竖线为当前帧", 19, ui.GRAY, right=True)
    return page


def frames(out, number, clip, sample):
    with np.load(out / "pred" / clip.split / f"group_{clip.index:04d}.npz") as data:
        row = read(data, clip)
    ticks = clip.ticks()
    rgb = camera(clip, row, ticks)
    scale, offsets = crop_plan(row)
    page = template(number, clip, row, scale)
    speed = len(row["distance"])/SECTION
    sample.update(asdict(clip), seed=row["seed"], kind=row["kind"], speed=speed,
                  source_steps=row["n"], peak_l=float(row["distance"].max()),
                  accepted=int(row["accept"].sum()), scale=scale,
                  mean_px=dict(zip(ARMS, row["px"].mean(1).tolist())),
                  peak_step_px=dict(zip(ARMS, row["step"].max(1).tolist())),
                  jumps20=dict(zip(ARMS, (row["step"] > 20.).sum(1).tolist())))
    for tick, raw in zip(ticks, rgb, strict=True):
        t = tick-clip.first
        image = page.copy()
        d, label = ImageDraw.Draw(image), ui.label
        full = Image.fromarray(raw)
        markers.mark_spawn(full, row["spawn"][t])
        ui.mark(full, row["target"][t])
        image.paste(full, (28, 106))
        label(d, 1636, 40, f"第 {tick} 帧    ·    {tick/ui.FPS:.1f} s    ·    {speed:g}×",
              22, right=True)
        ok, prev = row["accept"][t], row["previous"][t]
        state = ("匹配中" if prev else "切入匹配") if ok else ("切回基线" if prev else "沿用基线")
        label(d, 705, 383, f"W   {state}", 22, COLORS[1], True)
        status = "沿用已确认变换" if row["trusted"][t] else "等待确认"
        if row["confirmed"][t]:
            status = "确认新匹配"
        label(d, 925, 383, f"D   {status}", 22, COLORS[2], True)
        label(d, 1636, 383, f"距出生点   {row['distance'][t]:.2f} L", 22, right=True)
        label(d, 1636, 452, f"本段最远   {sample['peak_l']:.2f} L", 19, ui.GRAY, right=True)
        mat = np.column_stack([np.eye(2)*scale, offsets[t]])
        crop = Image.fromarray(cv2.warpAffine(raw, mat, (W, H), flags=cv2.INTER_CUBIC))
        for i, color in enumerate(COLORS):
            x, y = X[i], 184+63*i
            step = row["step"][i, t]
            label(d, 1045, y, ui.metric(row["px"][i, t]), 22, color, True, True)
            label(d, 1190, y, ui.metric(step), 22, ALERT if step > 20. else ui.PAPER, True, True)
            label(d, x+W-1, 508, f"位置误差   {row['units'][i, t]:.2f} L", 20, ui.GRAY, right=True)
            tile = crop.copy()
            p = row["xy"][i, t]*scale + offsets[t]
            ui.mark(tile, row["target"][t]*scale + offsets[t], p, row["size"][t]*scale, color)
            if (p < 0).any() or (p > [W-1, H-1]).any():
                ImageDraw.Draw(tile).rectangle((0, 0, 110, 35), fill=ui.INK)
                label(ImageDraw.Draw(tile), 8, 18, "预测出框", 18, color)
            image.paste(tile, (x, 532))
            at = x + (W-1)*t/(len(row["distance"])-1)
            d.line((at, 746, at, 825), ui.PAPER, 2)
        yield int(tick), image


def render(out, ffmpeg):
    clips = select(out)
    movie = out / "comparison.mp4"
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{ui.SIZE[0]}x{ui.SIZE[1]}", "-r", str(ui.FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    count, samples = 0, []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for number, clip in enumerate(clips, 1):
            sample = dict(first_video_frame=count)
            for tick, image in frames(out, number, clip, sample):
                if (clip.split, clip.index, tick) == POSTER:
                    image.save(out / "comparison.png")
                process.stdin.write(image.tobytes())
                count += 1
            samples.append(sample)
            print(sample, flush=True)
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
    if count != decoded or decoded != len(clips)*SECTION:
        raise ValueError(f"Expected {len(clips)*SECTION} frames, wrote {count}, decoded {decoded}")
    meta = dict(size=ui.SIZE, fps=ui.FPS, frames=count, decoded=decoded, samples=samples, arms=ARMS,
                selection="First two windows maximize W >20 px jumps in 75 source steps in the old "
                          "stationary and moving long sets. The other clips require full feasibility "
                          "and visibility of both points. Pick the mean A error nearest the median "
                          "for peak distances in (4,6], (6,8], and >8 L. Break ties by lower camera "
                          "index. Use free_visible only if free has no eligible example.",
                score_every_source_step=True, poster=POSTER)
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
