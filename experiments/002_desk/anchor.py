"""Single-point registration from a fixed keyframe for the pan-and-return pilot."""

from collections import Counter
from itertools import groupby

import cv2
import numpy as np

from heights import distribution


# One-based frame numbers. Only the first manual point initializes the tracker.
CHECKS = {21: "start", 101: "left", 201: "right", 281: "return"}
PHASES = (
    (40, "start", "HOLD CENTER", "Keep the box near the middle"),
    (90, "pan_left", "<<   PAN CAMERA LEFT", "Let the box move to the right third"),
    (110, "left", "HOLD LEFT", "Keep the box in view"),
    (190, "pan_right", "PAN CAMERA RIGHT   >>", "Pass through center to the opposite side"),
    (210, "right", "HOLD RIGHT", "Keep the box in view"),
    (260, "pan_back", "<<   RETURN TO CENTER", "Match the starting view"),
    (300, "return", "HOLD CENTER", "Hold until the image freezes"),
)


def cue(frame):
    end, phase, heading, detail = next(p for p in PHASES if frame <= p[0])
    return phase, f"{heading}      {frame} / 300", f"{detail}      {end-frame+1} frames left in this step"


def guide(frame):
    """Move the preview reticle horizontally. Its positions never enter the estimator."""
    x = np.interp(frame, [0, 40, 90, 110, 190, 210, 260, 300],
                  [640, 640, 830, 830, 450, 450, 640, 640])
    return int(round(x)), 360


class AnchorTracker:
    """Use scene features for a coarse warp, then track a local corner in both directions."""

    def __init__(self, source, point):
        self.source = source
        self.point = np.array(point, np.float32).reshape(1, 1, 2)
        self.orb = cv2.ORB_create(nfeatures=1200, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keys, self.descriptors = self.orb.detectAndCompute(source, None)
        self.template = cv2.getRectSubPix(source, (25, 25), tuple(self.point[0, 0]))

    def locate(self, gray):
        result = dict(valid=False, reason="few_matches", x_px=None, y_px=None,
                      inliers=0, fb_error_px=None, patch_correlation=None)
        if self.descriptors is None or self.template.std() < 5:
            result["reason"] = "weak_reference"
            return result
        keys, descriptors = self.orb.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 2:
            return result
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        matches = [a for a, b in pairs if a.distance < .76*b.distance]
        if len(matches) < 12:
            return result
        src = np.float32([self.keys[m.queryIdx].pt for m in matches])
        dst = np.float32([keys[m.trainIdx].pt for m in matches])
        warp, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.)
        if warp is None or not np.isfinite(warp).all():
            return result
        result["inliers"] = int(mask.sum())
        if mask.sum() < 12 or mask.mean() < .35:
            result["reason"] = "weak_consensus"
            return result
        guess = cv2.perspectiveTransform(self.point, warp)
        h, w = gray.shape

        def inside(p):
            return np.isfinite(p).all() and (p >= 14).all() and (p < [w-14, h-14]).all()

        if not inside(guess):
            result["reason"] = "outside_frame"
            return result
        lk = dict(winSize=(25, 25), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        point, ok, _ = cv2.calcOpticalFlowPyrLK(self.source, gray, self.point, guess.copy(), **lk)
        if not ok.item() or not inside(point) or np.linalg.norm(point - guess) > 20:
            result["reason"] = "local_match_failed"
            return result
        back, ok, _ = cv2.calcOpticalFlowPyrLK(gray, self.source, point, self.point.copy(), **lk)
        if not ok.item() or not np.isfinite(back).all():
            result["reason"] = "reverse_match_failed"
            return result
        result["fb_error_px"] = float(np.linalg.norm(back - self.point))
        if result["fb_error_px"] > 1.5:
            result["reason"] = "round_trip_failed"
            return result
        patch = cv2.getRectSubPix(gray, (25, 25), tuple(point[0, 0]))
        score = cv2.matchTemplate(patch, self.template, cv2.TM_CCOEFF_NORMED).item()
        result["patch_correlation"] = score
        if score < .65:
            result["reason"] = "appearance_changed"
            return result
        x, y = point[0, 0]
        result.update(valid=True, reason="ok", x_px=float(x), y_px=float(y))
        return result


def evaluate(images, rows, marks, progress):
    first = next(iter(CHECKS))
    tracker = AnchorTracker(images[first-1], marks[first])
    evaluated = []
    for gray, sample in zip(images, rows, strict=True):
        n = sample["frame"]
        result = tracker.locate(gray)
        mark = marks.get(n)
        error = None
        if mark is not None and result["valid"] and n != first:
            error = float(np.linalg.norm(np.array(mark) - [result["x_px"], result["y_px"]]))
        evaluated.append(dict(sample, **result, check=CHECKS.get(n), check_error_px=error,
                              manual_x_px=mark[0] if mark is not None else None,
                              manual_y_px=mark[1] if mark is not None else None))
        if n % 5 == 0:
            progress(n)
    return evaluated


def summarize_pan(rows):
    """Separate image framing from error against independently clicked test points."""
    valid = sum(r["valid"] for r in rows)
    gaps = [len(list(group)) for ok, group in groupby(rows, lambda r: r["valid"]) if not ok]
    stats = dict(frames=len(rows), valid_frames=valid, invalid_frames=len(rows)-valid,
                 valid_fraction=valid/len(rows), longest_gap_frames=max(gaps, default=0),
                 tracking_status_counts=dict(Counter(r["reason"] for r in rows)),
                 checks={}, phases={}, return_error_px=None, framing_change_px=None)
    for field in ("gray_mae", "geometry_valid_fraction", "frame_ms", "infer_ms", "check_error_px"):
        stats[field] = distribution(r.get(field) for r in rows)
    for _, phase, _, _ in PHASES:
        subset = [r for r in rows if r["phase"] == phase]
        if subset:
            stats["phases"][phase] = dict(frames=len(subset), tracked=sum(r["valid"] for r in subset))
    origin = None
    for r in rows:
        if not r.get("check"):
            continue
        mark = [r["manual_x_px"], r["manual_y_px"]] if r["manual_x_px"] is not None else None
        estimate = [r["x_px"], r["y_px"]] if r["valid"] else None
        if r["check"] == "start":
            origin = mark
        delta = (np.subtract(mark, origin).tolist() if mark is not None and origin is not None else None)
        stats["checks"][r["check"]] = dict(frame=r["frame"], manual_xy=mark, tracked_xy=estimate,
                                          delta_manual_xy=delta, error_px=r["check_error_px"])
        if r["check"] == "return":
            stats["return_error_px"] = r["check_error_px"]
            if delta is not None:
                stats["framing_change_px"] = float(np.linalg.norm(delta))
    return stats
