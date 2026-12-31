"""Causal 007-G five-point control. Inputs are only frozen E3 pixel correspondences."""

import numpy as np


def warp(points, gates, fixed_offset, single):
    """Fit local affine motion with bounded influence. No metric labels or camera pose."""
    # B x T x 5. Work in pixels around the click. Four extra points are RGB corners.
    x = (points[:, :1] - points[:, :1, :1]).astype(float)
    design = np.concatenate([np.ones_like(x[..., :1]), x/80], -1)
    delta = points - points[:, :1]
    prior = np.clip(gates.astype(float), .05, 1.)
    prior[..., 0] *= 1.5
    weight = prior
    ridge = np.diag([0., .035, .035])
    for _ in range(4):
        wt = (design * weight[..., None]).swapaxes(-2, -1)
        coef = np.linalg.solve(wt @ design + ridge, wt @ delta)
        residual = np.linalg.norm(delta - design @ coef, axis=-1)
        weight = prior / (1 + (residual / 4.)**2)
    motion = coef[..., 0, :]
    linear = coef[..., 1:, :] / 80.
    fit = points[:, :1, 0] + motion
    offset = (fixed_offset[..., None, :] @ linear)[..., 0, :] + fixed_offset
    # If the additional corners disagree or lie almost on a line, fall back to G3.
    support = (residual[..., 1:] <= 6).sum(-1)
    spread = np.linalg.svd(design[..., 1:, 1:], compute_uv=False)[..., -1]
    stable = ((support >= 3) & (spread > .36) &
              (np.linalg.norm(linear, axis=(-2, -1)) < .55))
    gain = np.clip((weight[..., 1:].sum(-1)-.5)/2.5, 0, 1) * stable
    base = points[..., 0, :]
    drift = np.linalg.norm(base-fit, axis=-1)
    # Trust a well supported fit more when the original point is an outlier.
    blend = gain * np.where(drift > 6., .9, .4)
    anchor = base + blend[..., None] * (fit-base)
    local = single - base
    predicted = anchor + local + .35 * gain[..., None] * (offset - local)
    return predicted.astype("f"), anchor.astype("f"), gain.astype("f")
