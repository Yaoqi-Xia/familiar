"""Score fixed-identity tracks in 640 x 360 RGB. Frame zero is the query."""

import numpy as np


SCALE = 224 / 640  # Letterbox translation cancels in coordinate differences.
CLASSES = ("visible", "occluded", "out_of_view")


def _rate(hits, total):
    return float(hits / total) if total else None


def _error_stats(errors):
    result = {"count": int(errors.size)}
    for unit, scale in (("px640", 1.0), ("px224", SCALE)):
        for name, fn in (("mean", np.mean), ("p50", np.median), ("p95", lambda x: np.percentile(x, 95))):
            result[f"{name}_{unit}"] = float(fn(errors) * scale) if errors.size else None
    return result


def _identity(truth, pred, visible, error):
    # Compare each prediction to other visible targets in this frame only.
    pair = visible[..., :, None] & visible[..., None, :] & ~np.eye(visible.shape[-1], dtype=bool)
    cross = np.linalg.norm(pred[..., :, None, :] - truth[..., None, :, :], axis=-1)
    eligible = int(pair.any(axis=-1).sum())
    closer = int(((cross < error[..., None]) & pair).any(axis=-1).sum())

    # Count each well-separated pair once. This also catches identical predictions at a tie.
    i, j = np.triu_indices(visible.shape[-1], k=1)
    target_gap = np.linalg.norm(truth[..., i, :] - truth[..., j, :], axis=-1) * SCALE
    pred_gap = np.linalg.norm(pred[..., i, :] - pred[..., j, :], axis=-1) * SCALE
    separated = pair[..., i, j] & (target_gap >= 10)
    pairs = int(separated.sum())
    collapsed = int((separated & (pred_gap <= 2)).sum())
    return {
        "visible_points_with_peers": eligible,
        "other_visible_target_closer": closer,
        "other_visible_target_closer_rate": _rate(closer, eligible),
        "pairs_at_least_10px224_apart": pairs,
        "pairs_predicted_within_2px224": collapsed,
        "pair_collapse_rate": _rate(collapsed, pairs),
    }


def recovery_events(xy, vis, pred_xy, pred_vis):
    """Count the frames from return to first visible report and first accurate report."""
    events = []
    for i, k, j in np.argwhere((vis[:, :-1] != 0) & (vis[:, 1:] == 0)):
        first = k + 1
        stop = first
        while stop < vis.shape[1] and vis[i, stop, j] == 0:
            stop += 1
        part = np.s_[i, first:stop, j]
        shown = pred_vis[part] == 0
        error = np.linalg.norm(pred_xy[part] - xy[part], axis=-1)
        accurate = shown & (error * SCALE < 2)
        events.append(dict(clip=int(i), anchor=int(j), source=CLASSES[vis[i, k, j]],
                           first_visible_frame=int(first),
                           display_delay_frames=int(np.argmax(shown)) if shown.any() else None,
                           accurate_delay_frames=int(np.argmax(accurate)) if accurate.any() else None))
    return events


def score(xy, vis, pred_xy, pred_vis):
    """Score [clip, frame, point] classes and matching [..., 2] coordinates.

    Include every ground-truth visible point, even when the model reports it hidden.
    The confusion matrix uses truth rows and prediction columns in class order.
    Empty subgroups have null statistics. A run must contain a visible target.
    """
    xy, pred_xy = (np.asarray(v, dtype=float) for v in (xy, pred_xy))
    vis, pred_vis = np.asarray(vis), np.asarray(pred_vis)
    if vis.ndim != 3 or pred_vis.shape != vis.shape or xy.shape != vis.shape + (2,) or xy.shape != pred_xy.shape:
        raise ValueError("Expected [clip, frame, point] classes and aligned xy pairs")
    previous, truth, pred = vis[:, :-1], vis[:, 1:], pred_vis[:, 1:]
    if not np.isin(vis, (0, 1, 2)).all() or not np.isin(pred, (0, 1, 2)).all():
        raise ValueError("Visibility classes must be 0, 1 or 2")
    visible = truth == 0
    if not visible.any():
        raise ValueError("No visible targets after initialization")
    xy, pred_xy = (np.where(visible[..., None], v[:, 1:], 0.0) for v in (xy, pred_xy))
    error = np.linalg.norm(pred_xy - xy, axis=-1)
    if not np.isfinite(error).all():
        raise ValueError("All visible targets need finite coordinates, including missed detections")
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (truth.astype(int), pred.astype(int)), 1)
    returns = {}
    for i in (1, 2):
        mask = visible & (previous == i)
        returns[CLASSES[i]] = {**_error_stats(error[mask]), "reported_visible": int((pred[mask] == 0).sum())}
    return {
        **_error_stats(error[visible]),
        "visibility_accuracy": float(np.mean(truth == pred)),
        "class_order": list(CLASSES),
        "confusion_matrix": matrix.tolist(),
        "recall": {name: _rate(matrix[i, i], matrix[i].sum()) for i, name in enumerate(CLASSES)},
        "visible_reported_occluded_rate": _rate(matrix[0, 1], matrix[0].sum()),
        "occluded_reported_visible_rate": _rate(matrix[1, 0], matrix[1].sum()),
        "first_visible_after": returns,
        "identity": _identity(xy, pred_xy, visible, error),
    }


def _formal_stats(errors):
    stats = _error_stats(errors)
    for key in ("mean", "p50", "p95"):
        stats[f"{key}_px720"] = 2 * stats[f"{key}_px640"] if errors.size else None
    return stats


def _formal_recovery(vis, accurate):
    """Measure 15 Hz simulated time within the uninterrupted return interval."""
    events = []
    for clip, k, anchor in np.argwhere((vis[:, :-1] != 0) & (vis[:, 1:] == 0)):
        start = k + 1
        hidden = np.flatnonzero(vis[clip, start:, anchor] != 0)
        stop = start + hidden[0] if hidden.size else vis.shape[1]
        good = np.flatnonzero(accurate[clip, start:stop, anchor])
        delay = int(good[0]) if good.size else None
        events.append(dict(clip=int(clip), anchor=int(anchor), source=CLASSES[int(vis[clip, k, anchor])],
                           first_visible_frame=int(start), visible_frames=int(stop - start),
                           delay_frames=delay, delay_s=None if delay is None else delay / 15))
    summary = {"events": events, "fps": 15, "max_error_px720": 5}
    for source in ("all", *CLASSES[1:]):
        group = [e for e in events if source == "all" or e["source"] == source]
        delays = [e["delay_s"] for e in group if e["delay_s"] is not None]
        timely = sum(d <= .5 for d in delays)
        summary[source] = dict(count=len(group), within_0_5s=timely,
                               rate_0_5s=_rate(timely, len(group)), late=len(delays) - timely,
                               unrecovered=len(group) - len(delays),
                               median_delay_s=float(np.median(delays)) if delays else None)
    return summary


def formal_score(xy, vis, pred_xy, pred_vis):
    """007-C. The px720 fields scale original distances to 1280 x 720.

    Report errors on all visible targets and separately on displayed ones.
    Recovery requires a visible report within 5 px720 of the same anchor.
    """
    report = score(xy, vis, pred_xy, pred_vis)
    xy, pred_xy = np.asarray(xy, float), np.asarray(pred_xy, float)
    vis, pred_vis = np.asarray(vis), np.asarray(pred_vis)
    if np.any(vis[:, 0] != 0) or not np.isfinite(xy[:, 0]).all():
        raise ValueError("The hold baseline requires a finite visible click for every anchor")

    mask = vis == 0
    mask[:, 0] = False
    shown = pred_vis[mask] == 0
    clicks = np.broadcast_to(xy[:, :1], xy.shape)[mask]
    errors = np.linalg.norm(pred_xy[mask] - xy[mask], axis=-1)
    hold = np.linalg.norm(clicks - xy[mask], axis=-1)
    motion = np.linalg.norm(pred_xy[mask] - clicks, axis=-1)
    click_set = xy[np.nonzero(mask)[0], 0]
    nearest = np.linalg.norm(pred_xy[mask][:, None] - click_set, axis=-1).min(axis=1)
    accurate = np.zeros_like(mask)
    accurate[mask] = shown & (2 * errors <= 5)
    moved = hold * 2 > 5
    report.update(_formal_stats(errors))
    report.update(
        visible_coverage=report["recall"]["visible"],
        shown_visible=_formal_stats(errors[shown]),
        accurate_visible_rate=float(accurate[mask].mean()),
        hold_first={**_formal_stats(hold), "accurate_visible_rate": float((2 * hold <= 5).mean())},
        from_click={**_formal_stats(motion), "target_moved_beyond_5px720": int(moved.sum()),
                    "still_within_5px720_rate": _rate((motion[moved] * 2 <= 5).sum(), moved.sum())},
        from_nearest_click={**_formal_stats(nearest),
                            "other_click_closer_rate": float((nearest < motion).mean())},
        recovery=_formal_recovery(vis, accurate),
    )
    return report
