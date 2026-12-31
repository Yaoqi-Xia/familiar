"""Causal stabilization of M5 fixed-view alignment. All states reset at placement."""
from math import hypot
import numpy as np


ALPHA = .20
MAX_UPDATE = 1.25
AGREEMENT = 3.


def advance(previous, goal):
    """Bound the change in the correction, leaving the underlying contact free to move."""
    dx,dy = goal[0]-previous[0],goal[1]-previous[1]
    gain = min(ALPHA,MAX_UPDATE/max(hypot(dx,dy),1.e-10))
    return (previous[0]+gain*dx,previous[1]+gain*dy)


def point(h,p):
    x,y = p
    z = h[2,0]*x+h[2,1]*y+h[2,2]
    if not np.isfinite(z) or z<=.18:
        return None
    return ((h[0,0]*x+h[0,1]*y+h[0,2])/z,(h[1,0]*x+h[1,1]*y+h[1,2])/z)


def relative(chart,wide):
    """Map original pixels back into M0's first-view coordinates."""
    try:
        h = np.linalg.solve(chart,wide)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(h).all() or h[2,2]<=.1:
        return None
    return h/h[2,2]


class Stabilizer:
    """Retain a confirmed relative transform across dropouts, independent of pet commands."""
    def __init__(self):
        self.last = self.trusted = None
        self.offset = (0.,0.)
        self.confirmed = False

    def step(self,first,raw,chart,wide,ok):
        # Compare both candidates at this frame's contact, excluding commanded motion.
        h = relative(chart,wide) if ok else None
        self.confirmed = False
        if h is not None and self.last is not None:
            a,b = point(h,first),point(self.last,first)
            if a is not None and b is not None and hypot(a[0]-b[0],a[1]-b[1])<=AGREEMENT:
                self.trusted = h
                self.confirmed = True
        self.last = h
        if self.trusted is not None:
            p = point(self.trusted,first)
            goal = point(chart,p) if p is not None else None
            if goal is not None:
                self.offset = advance(self.offset,(goal[0]-raw[0],goal[1]-raw[1]))
        return raw+self.offset


def compare(first,raw,chart,wide,ok):
    """A and W are frozen controls. B returns to zero and C freezes its screen offset."""
    out = {k:np.empty_like(raw,dtype=float) for k in 'BCD'}
    out['confirmed'] = np.zeros(len(raw),bool)
    b = c = (0.,0.)
    tracker = Stabilizer()
    for t,(p,a,h,w,valid) in enumerate(zip(first,raw,chart,wide,ok,strict=True)):
        correction = (0.,0.)
        if valid:
            q = point(w,p)
            if q is not None:
                correction = q[0]-a[0],q[1]-a[1]
                c = advance(c,correction)
        b = advance(b,correction)
        out['B'][t] = a+b
        out['C'][t] = a+c
        out['D'][t] = tracker.step(p,a,h,w,valid)
        out['confirmed'][t] = tracker.confirmed
    return out
