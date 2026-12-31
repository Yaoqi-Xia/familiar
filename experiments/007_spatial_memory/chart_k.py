"""Render the 007-K spatial targets, paired comparisons and held-out regressions."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .score_k import ARMS, OUT
else:
    from score_k import ARMS, OUT


INK = "#142E45"
DIM = "#536C81"
RULE = "#D5E1EA"
TEAL = "#006B60"
BLUE = "#245CBB"
SOFT = "#E6F5F1"
WHITE = "#FFFFFF"


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)


def chart(scores):
    image = Image.new("RGB", (1700, 1145), WHITE)
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=23, color=INK, bold=False, align="lm"):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor=align)

    def line(y):
        draw.line((50, y, 1650, y), fill=RULE, width=2)

    text(50, 60, "007K   /   首帧投影训练能改善定位吗？", 40, INK, True)
    text(1650, 60, "单目 RGB    ·    纯仿真    ·    640 × 360", 23, DIM, align="rm")
    text(50, 119, "定位误差以像素计，越小越好。所有落脚点预测都计入统计，包含低置信度帧。", 24, DIM)
    text(1650, 119, "绿色底纹标出每列最低值", 22, TEAL, align="rm")
    line(162)

    names = ("原版 H3", "新投影 + 原纠偏", "新投影，关闭纠偏", "新投影 + 重训纠偏")
    cols = (("短片均值", 490, 10), ("短片 P95", 680, 35), ("出生点出画", 890, 25),
            ("同终点分散", 1110, 7), ("回环终点", 1310, 7), ("静止 120 秒", 1535, 8))
    text(52, 207, "方案", 24, INK, True)
    for name, x, target in cols:
        text(x, 207, name, 24, INK, True, "mm")
    values = []
    for arm in ARMS:
        short = scores["test"][arm]
        long = scores["long"][arm]
        values.append((short["mean"], short["p95"], short["exit"], short["matched"],
                       long["loop_end"], long["seconds"]["120"]["sleep_end"]))
    for n, (arm, name) in enumerate(zip(ARMS, names, strict=True)):
        y = 270+65*n
        text(52, y, arm, 25, BLUE, True)
        text(110, y, name, 24)
        for m, (_, x, _) in enumerate(cols):
            value = values[n][m]
            best = value == min(v[m] for v in values)
            if best:
                draw.rounded_rectangle((x-76, y-24, x+76, y+24), radius=7, fill=SOFT)
            text(x, y, f"{value:.2f}", 26, TEAL if best else INK, best, "mm")
    line(509)
    text(52, 549, "本阶段目标", 23, DIM, True)
    for name, x, target in cols:
        text(x, 549, f"≤ {target}", 23, DIM, True, "mm")
    line(590)

    text(50, 646, "短片均值的变化与 95% 置信区间", 28, INK, True)
    text(50, 696, "负数代表误差下降，区间跨过零时改善尚不明确。", 21, DIM)
    draw.line((942, 627, 942, 1027), fill=RULE, width=2)
    pairs = (("B-A", "换投影"), ("C-B", "关纠偏"), ("D-B", "重训纠偏"),
             ("D-C", "恢复纠偏并重训"), ("D-A", "整体变化"))
    effects = scores["contrasts"]["test"]
    bound = max(abs(v) for k, _ in pairs for v in (*effects[k]["ci95"], effects[k]["delta"]))
    limit = max(.5, math.ceil(2*bound)*.5)
    xmid, width = 425, 146

    def pixel(v):
        return round(xmid + width*v/limit)

    for n in (-1, 0, 1):
        x = pixel(n*limit)
        draw.line((x, 770, x, 1027), fill=INK if n == 0 else RULE, width=2)
        text(x, 744, f"{n*limit:+g}" if n else "0", 19, DIM, align="mm")
    text(898, 744, "差值    [下限, 上限]", 20, DIM, align="rm")
    for i, (key, title) in enumerate(pairs):
        r = effects[key]
        lo, hi = r["ci95"]
        y = 791+53*i
        color = TEAL if hi < 0 else BLUE
        text(50, y, key.replace("-", "−"), 21, color, True)
        text(123, y, title, 20)
        draw.line((pixel(lo), y, pixel(hi), y), fill=color, width=4)
        for v in (lo, hi):
            x = pixel(v)
            draw.line((x, y-8, x, y+8), fill=color, width=3)
        x = pixel(r["delta"])
        draw.ellipse((x-7, y-7, x+7, y+7), fill=color)
        text(898, y, f"{r['delta']:+.2f}    [{lo:+.2f}, {hi:+.2f}]", 21, INK, align="rm")

    text(982, 646, "其他场景的平均误差", 28, INK, True)
    text(982, 696, "G 组只统计摄像头与宠物共同运动的路线。", 21, DIM)
    groups = [("unseen", "偏心出生"), ("long", "H 长片"), ("reg", "G 短片"), ("reglong", "G 长片")]
    if "fresh" in scores:
        groups.insert(0, ("fresh", "J 追加集"))
    if "holdout" in scores:
        groups.insert(0, ("holdout", "K 新场景"))
    text(982, 753, "组别", 22, DIM, True)
    for i, arm in enumerate(ARMS):
        text(1192+i*133, 753, arm, 22, BLUE, True, "mm")
    for n, (split, name) in enumerate(groups):
        y = 798+n*44
        text(982, y, name, 21)
        best = min(scores[split][a]["mean"] for a in ARMS)
        for i, arm in enumerate(ARMS):
            value = scores[split][arm]["mean"]
            x = 1192+i*133
            if value == best:
                draw.rounded_rectangle((x-55, y-20, x+55, y+20), radius=6, fill=SOFT)
            text(x, y, f"{value:.2f}", 22, TEAL if value == best else INK, value == best, "mm")
    line(1055)
    short, long = scores["test"]["A"], scores["long"]["A"]
    text(50, 1100, f"原测试 {short['clips']} 条短片、{long['clips']} 条长片，同终点共 {short['triples']} 组。"
         f"按相机轨迹聚类重采样 {scores['resamples']:,} 次。区间只反映场景差异。", 22, DIM)
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=OUT/"scores.json")
    parser.add_argument("--output", type=Path, default=OUT/"results.png")
    args = parser.parse_args()
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    followup = args.scores.parent/"holdout"/"scores.json"
    if followup.exists():
        scores["holdout"] = json.loads(followup.read_text(encoding="utf-8"))["stats"]
    chart(scores).save(args.output)
