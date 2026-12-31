"""Signed, per-frame surface heights in millimetres. No temporal smoothing."""

import cv2
import numpy as np


STRIDE = 3
REGIONS = ("reference", "control", "target")


def raster(vertices, width, height):
    result = np.zeros((height, width), np.uint8)
    cv2.fillPoly(result, [np.asarray(vertices, np.int32)], 1)
    return result


def region_masks(regions, width, height):
    # Exclude one pixel at the perimeter before sampling the same grid as the model.
    kernel = np.ones((3, 3), np.uint8)
    return [cv2.erode(raster(p, width, height), kernel)[::STRIDE, ::STRIDE].astype(bool)
            for p in regions]


def check_region(vertices, existing, width, height):
    if len(vertices) != 4 or any(not (0 <= x < width and 0 <= y < height) for x, y in vertices):
        return "Click four corners inside the camera image."
    if len(set(map(tuple, vertices))) != 4:
        return "Choose four distinct corners."
    contour = np.asarray(vertices, np.int32)
    edges = np.roll(contour, -1, axis=0) - contour
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    # Simple quadrilaterals have four consistent turns or one reflex vertex.
    if np.any(turns == 0) or np.count_nonzero(turns > 0) == 2:
        return "Follow the perimeter in order. Do not cross the edges."
    area = cv2.contourArea(contour)
    if area < (2500, 720, 324)[len(existing)] or region_masks([vertices], width, height)[0].sum() < 30:
        return "Choose a larger area."
    mask = raster(vertices, width, height)
    if any((mask & raster(other, width, height)).any() for other in existing):
        return "Leave space between the three regions."
    return None


def fit_plane(points):
    """Fit a dominant plane to finite reference points in mm, facing the camera."""
    p = np.asarray(points, dtype=np.float64)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0)]
    if len(p) < 50:
        return None
    # Repeat the same spatial sampling for identical inputs to avoid estimator jitter.
    rng = np.random.default_rng(42)
    sample = p[rng.choice(len(p), min(640, len(p)), replace=False)]
    a, b, c = sample[rng.integers(len(sample), size=(3, 64))]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-6
    if not usable.any():
        return None
    normals = normals[usable] / lengths[usable, None]
    offsets = (normals * a[usable]).sum(axis=1)
    errors = np.abs(np.einsum("ij,kj->ik", normals, sample) - offsets[:, None])
    best = np.argmin(np.median(errors, axis=1))
    normal, offset = normals[best], offsets[best]
    for _ in range(3):
        residual = np.einsum("ij,j->i", p, normal) - offset
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        keep = np.abs(residual) <= np.clip(3.5 * sigma, 2., 15.)
        if keep.mean() < 0.60:
            return None
        q = p[keep]
        center = q.mean(axis=0)
        centered = q - center
        values, axes = np.linalg.eigh(centered.T @ centered / len(q))
        # Reject collinear or volumetric point sets.
        if values[1] < 4. or values[0] > 0.16 * values[1]:
            return None
        normal = axes[:, 0]
        if normal @ center > 0:
            normal = -normal
        offset = float(normal @ center)
    return normal, offset, float(keep.mean()), float(np.sqrt(max(0., values[0])))


def measure(points_m, mask, regions):
    """Use three disjoint polygon masks sampled on the point grid."""
    valid = mask & np.isfinite(points_m).all(axis=-1) & (points_m[..., 2] > 0)
    row = dict(geometry_valid_fraction=float(valid.mean()), valid=False, reason="",
               nx=None, ny=None, nz=None, camera_height_mm=None,
               plane_inlier_fraction=None, plane_rms_mm=None,
               control_mm=None, height_mm=None, target_spread_mm=None)
    patches = {}
    for name, region in zip(REGIONS, regions, strict=True):
        flags = valid[region]
        row[name + "_fraction"] = float(flags.mean()) if flags.size else 0.
        if flags.sum() >= 25 and row[name + "_fraction"] >= 0.50:
            patches[name] = points_m[region & valid].astype(np.float64) * 1000.
    plane = fit_plane(patches["reference"]) if "reference" in patches else None
    if plane is None:
        row["reason"] = "no_reference_plane"
        return row
    n, offset, fraction, rms = plane
    row.update(nx=float(n[0]), ny=float(n[1]), nz=float(n[2]), camera_height_mm=-offset,
               plane_inlier_fraction=fraction, plane_rms_mm=rms)
    if "control" in patches:
        row["control_mm"] = float(np.median(patches["control"] @ n - offset))
    if "target" not in patches:
        row["reason"] = "no_target"
        return row
    distances = patches["target"] @ n - offset
    value = np.median(distances)
    row.update(valid=True, height_mm=float(value),
               target_spread_mm=float(np.median(np.abs(distances - value))))
    return row


def distribution(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not a.size:
        return None
    low, mid, high = np.percentile(a, [5, 50, 95])
    return dict(count=len(a), p05=float(low), median=float(mid), p95=float(high),
                p95_absolute_deviation=float(np.percentile(np.abs(a - mid), 95)))


def summarize(rows, truth_mm):
    def series(key):
        return distribution(row[key] for row in rows)

    heights = series("height_mm")
    count = sum(row["valid"] for row in rows)
    result = dict(frames=len(rows), valid_frames=count, invalid_frames=len(rows) - count,
                  valid_fraction=count / len(rows), measured_mm=truth_mm, height_mm=heights,
                  bias_mm=None, control_invalid_frames=sum(row["control_mm"] is None for row in rows),
                  plane_invalid_frames=sum(row["nx"] is None for row in rows))
    if heights and truth_mm is not None:
        result["bias_mm"] = heights["median"] - truth_mm
    for key in ("control_mm", "camera_height_mm", "plane_rms_mm", "plane_inlier_fraction",
                "geometry_valid_fraction", "target_spread_mm", "gray_mae", "infer_ms", "frame_ms"):
        result[key] = series(key)
    normals = np.array([[r["nx"], r["ny"], r["nz"]] for r in rows if r["nx"] is not None])
    if len(normals):
        axis = np.median(normals, axis=0)
        axis /= np.linalg.norm(axis)
        angles = np.degrees(np.arccos(np.clip(normals @ axis, -1., 1.)))
        result.update(median_normal=axis.tolist(), normal_deviation_deg=distribution(angles))
    return result


def compare(stages):
    """Only use completed phases from one fixed-camera session."""
    valid = {k: v["height_mm"] for k, v in stages.items()
             if v["complete"] and v["height_mm"] is not None}
    result = {}
    for left, right in (("A1", "A2"), ("A2", "A3"), ("A1", "A3")):
        if left in valid and right in valid:
            a, b = valid[left], valid[right]
            result[left + "_" + right] = dict(
                ordered=a["median"] < b["median"],
                intervals_overlap=max(a["p05"], b["p05"]) <= min(a["p95"], b["p95"]),
                median_difference_mm=b["median"] - a["median"])
    if "A1" in valid and "A4" in valid:
        base, final = valid["A1"], valid["A4"]["median"]
        result.update(empty_shift_mm=final - base["median"],
                      returned_to_baseline=base["p05"] <= final <= base["p95"])
    return result
