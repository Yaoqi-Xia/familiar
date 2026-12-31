"""CPU controls for 007-E. Both use unmarked RGB and original pixel centers."""

from pathlib import Path
import sys

import cv2
import numpy as np


# Use the 004 components directly, without loading its camera or display entry point.
_EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_EXPERIMENTS / branch) for branch in ("004_visible_ball", "002_desk")]
try:
    from pin import Pin
    from anchor import AnchorTracker
finally:
    del sys.path[:2]


class _FramePairs:
    """Share identical global ORB work across 004 fallbacks on this frame only.

    Each Pin still owns its own reference patch, last location, homography
    checks and optical flow. All queries have the same source and target RGB.
    """

    def __init__(self, orb, matcher):
        self._orb, self._matcher = orb, matcher
        self._features = self._pairs = None

    def detectAndCompute(self, image, mask):
        if self._features is None:
            self._features = self._orb.detectAndCompute(image, mask)
        return self._features

    def knnMatch(self, query, train, k):
        if self._pairs is None:
            self._pairs = self._matcher.knnMatch(query, train, k=k)
        return self._pairs


class E1:
    """Replay the 004 local tracker with its original keyframe fallback."""

    def __init__(self, rgb0, clicks):
        gray = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY)
        self.pins = []
        for point in clicks:
            # The original mouse-click interface accepts integer pixels.
            try:
                pin = Pin(gray, tuple(map(round, point)), AnchorTracker)
            except ValueError as exc:
                if str(exc) not in ("Pick a textured corner", "Pick a point farther from the edge"):
                    raise
                pin = None
            self.pins.append(pin)
        self.initialized = np.array([pin is not None for pin in self.pins])
        if self.initialized.any():
            first = next(p.reference for p in self.pins if p is not None)
            self._orb, self._matcher = first.orb, first.matcher

    def step(self, rgb, coarse_xy=None, coarse_vis=None):
        """Coarse estimates are unused. A rejected click stays missing for the entire clip."""
        xy = np.full((len(self.pins), 2), np.nan, np.float32)
        vis = np.ones(len(self.pins), np.uint8)
        if self.initialized.any():
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            frame = _FramePairs(self._orb, self._matcher)
            for i, pin in enumerate(self.pins):
                if pin is not None:
                    pin.reference.orb = pin.reference.matcher = frame
                    point, _ = pin.locate(gray)
                    if point is not None:
                        xy[i], vis[i] = point, 0
        return xy, vis


class E2:
    """Refine C with an immutable 64 px template in a local 160 px RGB crop."""

    def __init__(self, rgb0, clicks):
        gray = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY)
        self.patches = []
        for click in clicks:
            patch = cv2.getRectSubPix(gray, (64, 64), tuple(map(float, click)))
            self.patches.append(patch if patch.std() >= 8 else None)

    @staticmethod
    def _refine(gray, patch, point):
        x, y = map(float, point)
        h, w = gray.shape
        if not (0 <= x < w and 0 <= y < h):
            return point
        # Equal crop parity gives a 97 x 97 response with zero offset at (48, 48).
        area = cv2.getRectSubPix(gray, (160, 160), (x, y))
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (i, j) = cv2.minMaxLoc(scores)
        if score < .85 or i in (0, 96) or j in (0, 96):
            return point
        dx = Pin._offset(*scores[j, i-1:i+2])
        dy = Pin._offset(*scores[j-1:j+2, i])
        # Same binary confidence criteria as the 004 local search. Ambiguous
        # correspondences keep C's coordinate and never alter its memory.
        scores[max(0, j-7):j+8, max(0, i-7):i+8] = -1
        u, v = x + i - 48 + dx, y + j - 48 + dy
        if cv2.minMaxLoc(scores)[1] > score - .08 or not (0 <= u < w and 0 <= v < h):
            return point
        return u, v

    def step(self, rgb, coarse_xy, coarse_vis):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        xy = np.array(coarse_xy, dtype=np.float32, copy=True)
        for i, patch in enumerate(self.patches):
            if patch is not None:
                xy[i] = self._refine(gray, patch, xy[i])
        return xy, np.array(coarse_vis, copy=True)
