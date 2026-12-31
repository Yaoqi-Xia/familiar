"""RGB-only logical body for 007-J. The calling code supplies its estimated foot."""
from math import ceil, floor, isfinite

import cv2
import numpy as np


COLORS = {"red": (243, 37, 45), "blue": (38, 100, 249), "green": (31, 216, 96)}


def sphere(rgb, foot, diameter, color="red", *, copy=True):
    """Draw a subpixel shaded disc, touching the desk at foot in pixel-center units.

    The outside edge includes the white outline. The sensor frame remains clean
    by default. Pass copy=False only to edit a disposable buffer.
    """
    out = rgb.copy() if copy else rgb
    x, y = map(float, foot)
    r = float(diameter) / 2
    if r <= 0 or not (isfinite(x) and isfinite(y) and isfinite(r)):
        return out
    y -= r
    h, w = out.shape[:2]
    x0, x1 = max(0, floor(x-r)), min(w, ceil(x+r)+1)
    y0, y1 = max(0, floor(y-r)), min(h, ceil(y+r)+1)
    if x0 >= x1 or y0 >= y1:
        return out
    base = np.asarray(COLORS[color] if isinstance(color, str) else color, np.float32)
    u = np.arange(x0, x1, dtype=np.float32) - x
    v = np.arange(y0, y1, dtype=np.float32)[:, None] - y
    # The linear area ramp keeps the edge continuous under subpixel motion.
    edge = (r + .5) - np.sqrt(u*u + v*v)
    alpha = edge.clip(0, 1)[..., None]
    inner = (edge - min(.95, .12*r)).clip(0, 1)[..., None]
    u /= r
    v /= r
    light = (.99 - .19*v - .09*u - .11*(u*u + v*v)).clip(.50, 1.03)
    shine = (.93 - 15*((u+.32)**2 + (v+.38)**2)).clip(0, .93)
    face = light[..., None] * base
    face += (255 - face) * shine[..., None]
    paint = 255 + (face - 255) * inner
    roi = out[y0:y1, x0:x1]
    roi[:] = np.rint(roi + (paint - roi) * alpha).clip(0, 255)
    return out


def composite(frames, feet, diameters, color="red", size=(224, 126)):
    """Rasterize at camera resolution before the same INTER_AREA resize as H3."""
    n = len(frames)
    if len(feet) != n:
        raise ValueError("Need one estimated foot per RGB frame")
    diameters = np.broadcast_to(np.asarray(diameters), (n,))
    dest = np.empty((n, size[1], size[0], 3), dtype=np.uint8)
    buffer = np.empty(frames[0].shape, dtype=np.uint8) if n else None
    for i, (frame, foot, diameter) in enumerate(zip(frames, feet, diameters)):
        np.copyto(buffer, frame)
        sphere(buffer, foot, diameter, color, copy=False)
        cv2.resize(buffer, size, dst=dest[i], interpolation=cv2.INTER_AREA)
    return dest
