"""Recompute the published 007 metrics from the adjacent numeric extracts."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, quantiles


ROOT = Path(__file__).resolve().parent


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def trajectory(filename, lengths):
    steps = Counter()
    for record in rows(filename):
        clip = int(record.pop("clip"))
        steps[clip] += 1
        check(f"{filename} clip {clip}", int(record.pop("step")), steps[clip])
        errors = {k: int(v) for k, v in record.items()}
        if min(errors.values()) < 0:
            raise ValueError(f"{filename} clip {clip}: negative error")
        yield errors
    check(f"{filename} clip lengths", Counter(steps.values()), Counter(lengths))


def position_means(records, *columns):
    return tuple(round(mean(r[key] for r in records) / 1000, 2) for key in columns)


def spatial_memory():
    test = list(trajectory("h.csv", {96: 256}))
    off = [r for r in test if r["origin_outside"] == 1]
    check("H off-screen count", len(off), 3173)
    scores = position_means(test, "G3_mpx", "H2_mpx", "H3_mpx")
    outside = position_means(off, "G3_mpx", "H3_mpx")
    check("H means", scores, (30.27, 14.69, 14.32))
    check("H off-screen means", outside, (119.60, 43.87))
    print(f"H   {len(test):,} steps, mean px G3/H2/H3 {scores}")
    print(f"    {len(off):,} with origin out of frame, G3/H3 {outside}")


def correction():
    long = list(trajectory("m6.csv", {450: 11, 900: 11, 1800: 11}))
    scores = position_means(long, "W_pos_mpx", "D_pos_mpx")
    jumps = tuple(sum(r[k] > 20000 for r in long) for k in ("W_step_mpx", "D_step_mpx"))
    check("M6 means", scores, (6.19, 4.31))
    check("M6 jumps", jumps, (103, 0))
    print(f"M6  {len(long):,} steps, mean px W/D {scores}, step errors >20 px {jumps}")


def live_camera(summary):
    log = list(rows("n.csv"))
    check("N frame count", len(log), 2262)
    for key, count, expected_p95 in (("1", 1148, 28.97), ("2", 1114, 28.00)):
        info = summary["n"][key]
        check("N input", (info["width"], info["height"]), (1280, 720))
        check("N logged mismatches", info["mismatches"], 0)
        frames = [r for r in log if r["session"] == key]
        check("N receipt count", len(frames), count)
        times = []
        for i, r in enumerate(frames, 1):
            check(f"N{key} frame", int(r["frame"]), i)
            check(f"N{key} submitted", r["submitted"], "1")
            times.append((int(r["ack_us"]) - int(r["capture_us"])) / 1000)
        if min(times) < 0:
            raise ValueError("ACK preceding capture")
        elapsed = int(frames[-1]["capture_us"]) - int(frames[0]["capture_us"])
        fps = round((count - 1) * 1e6 / elapsed, 2)
        p95 = round(quantiles(times, n=100, method="inclusive")[94], 2)
        check("N FPS and latency", (fps, p95), (16.65, expected_p95))
        print(f"N{key}  {fps:.2f} FPS, {len(times)} ACKs, P95 {p95:.2f} ms")
    marks = summary["viewpoint"]["manual_errors_px"]
    manual = round(mean(marks), 2)
    check("N viewpoint trial", (len(marks), manual), (6, 10.14))
    print(f"    Separate viewpoint trial, {len(marks)} manual checks, mean {manual} px")


def prediction(summary):
    models = summary["q_seeds"]
    for model, expected in (("C", (43.7, 0.1022)), ("E", (62.3, 0.0895))):
        runs = [models[f"{model}_{seed}"] for seed in (72001, 72002)]
        recall = round(100 * mean(r["first_hits"] / r["first_total"] for r in runs), 1)
        error = round(mean(r["four_lengths"] for r in runs), 4)
        check("Q recall and four-step error", (recall, error), expected)
        print(f"Q-{model} two-seed first obstacle recall {recall}%, four-step error {error} L")
        if model == "C":
            rise = round(100 * mean(r["shifted_action_error_rise"] for r in runs), 1)
            check("Q shifted action", rise, 16.6)
            print(f"    Shifting requested actions increased feature error by {rise}%")
    for arm, expected in (("C", 75), ("C_guard", 22), ("E", 69), ("E_guard", 25)):
        episodes = [r for r in rows("q_routes.csv") if r["arm"] == arm]
        check(arm + " scene IDs", sorted(int(r["scene"]) for r in episodes), list(range(256)))
        reachable = [r for r in episodes if r["kind"] != "edge"]
        safe = sum(r["reached"] == "1" and r["collision"] == r["breach"] == "0"
                   for r in reachable)
        check(arm + " arrivals", (safe, len(reachable)), (expected, 224))
        print(f"    Q-{arm} safe arrivals {safe}/{len(reachable)}")
    trial = summary["q_live"]
    fresh = list(rows("q_updates.csv"))
    check("Q update count", len(fresh), 250)
    check("Q distinct source frames", len({r["source_index"] for r in fresh}), len(fresh))
    elapsed = int(fresh[-1]["capture_us"]) - int(fresh[0]["capture_us"])
    hz = round((len(fresh) - 1) * 1e6 / elapsed, 2)
    fps = round((trial["frames"] - 1) * 1e6 / trial["elapsed_us"], 2)
    check("Q camera and prediction", (fps, hz), (16.65, 4.17))
    print(f"Q   Advisory demo, {fps} camera FPS, {len(fresh)} fresh predictions at {hz} Hz")


if __name__ == "__main__":
    sessions = json.loads((ROOT / "sessions.json").read_text(encoding="utf-8"))
    spatial_memory()
    correction()
    live_camera(sessions)
    prediction(sessions)
    print("All reported values match the numeric extracts.")
