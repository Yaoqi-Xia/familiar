"""Post-inference views for the J viewer and offline film. No model imports."""
from math import cos, isfinite, sin

import cv2
import numpy as np

if __package__:
    from .render_j import sphere
else:
    from render_j import sphere


SKINS = ("Ginger", "Dusk")


def _cat(phase, dx, walking, skin):
    """An original debug puppet. The paws meet at the bottom center of the tile."""
    if skin not in SKINS:
        raise ValueError(f"Unknown skin {skin}")
    fur, dark, trim = (((244, 161, 65), (189, 88, 31), (22, 155, 147))
                       if skin == SKINS[0] else ((119, 144, 201), (66, 84, 140), (245, 172, 58)))
    ink, cream, pink = (47, 32, 43), (255, 244, 213), (253, 163, 150)
    rgba = np.zeros((160, 176, 4), np.uint8)
    stride = sin(phase*1.25) if walking else 0.
    bob = round(3*abs(stride) if walking else 1.5*sin(phase*.23))
    eye = 1 if phase % 59 in (32, 33) else 8
    look = int(round(5*np.clip(dx, -1, 1)))

    def ellipse(x, y, w, h, color, border=0):
        cv2.ellipse(rgba, (x, y), (w, h), 0, 0, 360, (*color, 255), -1)
        if border:
            cv2.ellipse(rgba, (x, y), (w, h), 0, 0, 360, (*ink, 255), border)

    def path(points, color, width):
        cv2.polylines(rgba, [np.int32(points)], False, (*color, 255), width)

    # A swaying tail, walking gait, eye blink and a small brass bell.
    tip = (149+round(8*cos(phase*.23)), 68+round(11*sin(phase*.22)))
    tail = [(111, 133), (133, 125), (146, 108), (150, 93), tip]
    for color, width in ((ink, 29), (dark, 21), (cream, 17)):
        path(tail if color != cream else tail[-2:], color, width)
    ellipse(88, 114, 42, 36, fur, 5)
    ellipse(88, 123, 26, 25, cream)
    for i in (-1, 1):
        lift = round(max(0., i*stride)*9)
        ellipse(88+i*20, 146-lift, 17, 11, cream, 5)
    ellipse(88, 100, 38, 12, trim, 4)
    ellipse(88, 114, 8, 8, (250, 206, 57), 3)
    for i in (-1, 1):
        triangle = np.int32([(88+i*52, 56-bob), (88+i*45, 8-bob), (88+i*9, 37-bob)])
        cv2.fillConvexPoly(rgba, triangle, (*fur, 255))
        cv2.polylines(rgba, [triangle], True, (*ink, 255), 5)
        cv2.fillConvexPoly(rgba, np.int32([(88+i*42, 46-bob), (88+i*39, 23-bob),
                                         (88+i*24, 40-bob)]), (*pink, 255))
    ellipse(88, 65-bob, 55, 39, fur, 5)
    for i in (-1, 0, 1):
        path([(88+i*14, 33-bob), (88+i*12, (44 if not i else 40)-bob)], dark, 5)
    for i in (-1, 1):
        xx = 88 + i*21 + look
        ellipse(xx, 65-bob, 6, eye, ink)
        if eye > 2:
            ellipse(xx-2, 62-bob, 2, 2, cream)
        ellipse(88+look+i*35, 75-bob, 6, 3, pink)
        ellipse(88+look+i*9, 82-bob, 15, 12, cream)
    ellipse(88+look, 76-bob, 5, 4, ink)
    path([(81+look, 84-bob), (88+look, 81-bob), (95+look, 84-bob)], ink, 3)
    return rgba


def character(rgb, foot, diameter, tick, action, skin=SKINS[0]):
    """Put the midpoint of the supporting paws at the corrected contact."""
    out = rgb.copy()
    x, y = map(float, foot)
    d = float(diameter)
    if not all(map(isfinite, (x, y, d))) or d <= 0:
        return out
    sprite = _cat(tick, action[0], np.linalg.norm(action) > 1.e-4, skin)
    h, w = rgb.shape[:2]
    sh, sw = sprite.shape[:2]
    scale = d / 110.
    # The image boundary after row 159 is at y=159.5 in pixel-center units.
    left, top = x - scale*88, y - scale*(sh-.5)
    x0, y0 = max(0, int(np.floor(left))-1), max(0, int(np.floor(top))-1)
    x1, y1 = min(w, int(np.ceil(left+scale*sw))+1), min(h, int(np.ceil(y))+1)
    if x0 >= x1 or y0 >= y1:
        return out
    # The sprite is premultiplied. A box prefilter avoids sparkles in motion.
    shrink = min(1., 2*scale)
    if shrink < .95:
        sprite = cv2.resize(sprite, (max(1, round(sw*shrink)), max(1, round(sh*shrink))),
                            interpolation=cv2.INTER_AREA)
    rx, ry = sw*scale / sprite.shape[1], sh*scale / sprite.shape[0]
    mat = np.float32([[rx, 0, left+.5*(rx-scale)-x0], [0, ry, top+.5*(ry-scale)-y0]])
    patch = cv2.warpAffine(sprite, mat, (x1-x0, y1-y0))
    roi = out[y0:y1, x0:x1]
    keep = (255-patch[:, :, 3:]).astype(np.uint16)
    roi[:] = patch[:, :, :3] + (roi * keep + 127)//255
    return out


def views(rgb, arm, result, initial, tick, action, skin=SKINS[0]):
    """Return clean, reconstructed model and user RGB. Display skins never enter inference."""
    foot = initial if result is None else result["foot"]
    point = initial if result is None else result["xy"]
    d = 24. if result is None else result["diameter"]
    model = sphere(rgb, foot, d) if result is not None and arm in ("B", "C", "D") else rgb.copy()
    return rgb, model, character(rgb, point, d, tick, action, skin)
