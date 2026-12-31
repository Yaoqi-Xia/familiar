"""Register one visible landmark. Never track on a composited camera image."""

import cv2
import numpy as np


class Pin:
    """Use the original texture for local search and a full keyframe for recovery."""

    def __init__(self, gray, point, tracker_factory, *, local=True):
        x, y = point
        h, w = gray.shape
        if not (20 <= x < w-20 and 20 <= y < h-20):
            raise ValueError("Pick a point farther from the edge")
        patch = gray[y-16:y+17, x-16:x+17].copy()
        if patch.std() < 8:
            raise ValueError("Pick a textured corner")
        self.reference = tracker_factory(gray.copy(), point)
        self.patch = patch
        self.last = point
        self.local = local

    @staticmethod
    def _offset(left, center, right):
        # Subpixel peak of a parabola through the three correlation samples.
        denominator = float(left) - 2*float(center) + float(right)
        return .5 * (float(left) - float(right)) / denominator if denominator < -1e-6 else 0.

    def _nearby(self, gray):
        x, y = (round(c) for c in self.last)
        left, top = max(0, x-80), max(0, y-80)
        region = gray[top:y+81, left:x+81]
        scores = cv2.matchTemplate(region, self.patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (i, j) = cv2.minMaxLoc(scores)
        if score < .85 or i in (0, scores.shape[1]-1) or j in (0, scores.shape[0]-1):
            return None
        dx = self._offset(*scores[j, i-1:i+2])
        dy = self._offset(*scores[j-1:j+2, i])
        scores[max(0, j-7):j+8, max(0, i-7):i+8] = -1
        if cv2.minMaxLoc(scores)[1] > score - .08:
            return None
        return left+i+16+dx, top+j+16+dy

    def locate(self, gray):
        if self.local and self.last is not None:
            match = self._nearby(gray)
            if match is not None:
                self.last = match
                return match, "local"
        result = self.reference.locate(gray)
        if not result["valid"]:
            self.last = None
            return None, result["reason"]
        self.last = (result["x_px"], result["y_px"])
        return self.last, "keyframe"
