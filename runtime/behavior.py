"""Hand-authored logical motion in desk lengths with a conservative exploration envelope."""
from math import atan2,cos,sin,pi
import random
import cv2
import numpy as np


def inside_polygon(polygon,point):
    if not len(polygon):
        return True
    return cv2.pointPolygonTest(polygon,tuple(map(float,point)),True)>=.5


def view_margin(center,size):
    x,y = center
    return min(x-.76*size-3,636-.76*size-x,y-1.36*size-3,356-.56*size-y)


def fits(center,size):
    return size>0 and view_margin(center,size)>0


class Body:
    def __init__(self,limit=6):
        self.pos = np.zeros(2)
        self.vector = np.zeros(2)
        self.goal = np.zeros(2)
        self.limit = limit
        self.plan = 'idle'
        self.action = 'idle'
        self.speed = 0.
        self.heading = pi/2
        self.rest = 0.
        self.polygon = []
        self.random = random.Random(707)
        self.note = ''
        self.requested = np.zeros(2)
        self.contact = False
        self._reset_detour()

    def _reset_detour(self):
        self._side = 0
        self._look = 0.
        self._remaining = None
        self._stuck = 0.

    def set_polygon(self,points):
        if not len(points):
            self.polygon = []
            return True
        contour = np.asarray(points,np.float32).reshape(-1,2)
        if (len(contour)<3 or not np.isfinite(contour).all() or not cv2.isContourConvex(contour)
            or not inside_polygon(contour,(0,0)) or not inside_polygon(contour,self.pos)):
            return False
        self.polygon = contour
        return True

    def key(self,k):
        self._reset_detour()
        self.vector[:] = 0.
        self.rest = 0.
        if k=='limit':
            self.limit = {4:6,6:8,8:0,0:4}[self.limit]
            self.plan = 'home' if self.limit and np.linalg.norm(self.pos)>self.limit else 'idle'
        elif k=='auto':
            self.plan = 'idle' if self.plan=='auto' else 'auto'
            self.goal = self.pos.copy()
        elif k=='route':
            self.plan = 'route' if self.plan!='route' else 'idle'
            self.goal = np.array([self.limit or 12.,0.])
        else:
            self.plan = 'home' if k=='home' else 'idle'

    def move(self,dx,dy):
        v = np.array([dx,dy],float)
        if not np.isfinite(v).all():
            return
        self.vector = v/max(1.,np.linalg.norm(v))
        if np.linalg.norm(v)>0:
            self._reset_detour()
            self.plan = 'manual'

    def radius(self,grade):
        if grade=='good':
            return self.limit or float('inf')
        return 4. if grade=='fair' else 0.

    def ring(self,grade):
        radius = self.radius(grade)
        if radius==0 or not np.isfinite(radius):
            return []
        angle = np.arange(65)*(2*pi/64)
        return radius*np.column_stack([np.cos(angle),np.sin(angle)])

    def wander(self,radius):
        self._reset_detour()
        r = self.random
        if np.linalg.norm(self.pos)>3 or r.random()<.18:
            self.goal = np.zeros(2)
        else:
            a = r.uniform(-pi,pi)
            d = r.uniform(.8,min(3.,radius)) if r.random()<.65 else r.uniform(2,min(8.,radius))
            self.goal = d*np.array([cos(a),sin(a)])
        self.action = r.choice(('idle','look','look','rest'))
        self.rest = r.uniform(.8,2.7)

    def _steer(self,delta,speed,dt,radius,footprint,allow):
        """Choose a short clear heading. Every executed segment gets its own check."""
        length = np.linalg.norm(delta)
        forward = delta/length
        if self._remaining is None:
            self._remaining = 4.+2.*length/speed
        self._remaining -= dt
        if self._remaining<=0. or self._stuck>3.:
            self.contact = True
            self.action = 'look'
            if self.plan=='home':
                self.key('stop')
                self.note = '回家路线受阻 · 已停下'
            else:
                self.key('home')
                self.note = '路线受阻 · 尝试回家'
            return None

        reach = min(.65,length)
        direct = self.pos+self.requested
        if allow(self.pos,self.pos+forward*reach) and allow(self.pos,direct):
            self._stuck = 0.
            self._look = 0.
            # A short opening at a corner should not flip the detour side.
            if self._side and allow(self.pos,self.pos+delta):
                self._side = 0
            return direct
        self.contact = True
        if not self._side and self._look<=0.:
            self._look = .27
        self._stuck += dt
        self.action = 'look'
        if self._look>0.:
            self._look = max(0.,self._look-dt)
            self.note = '前方受阻 · 正在观察'
            if self._look>0.:
                return None
        # Sweep around the target. Prefer the current side until its fan is
        # exhausted, then try the opposite one. A fresh encounter tries both.
        tangent = np.array([-forward[1],forward[0]])
        sides = (self._side,-self._side) if self._side else (1,-1)
        angles = (20,35,50,65,80,95,110,125)
        options = ((s,a) for s in sides for a in angles) if self._side else (
                  (s,a) for a in angles for s in sides)
        for sign,angle in options:
            a = angle*pi/180.
            direction = forward*cos(a)+tangent*(sign*sin(a))
            probe = self.pos+direction*.65
            if (np.linalg.norm(probe)>radius+1.e-7 or not inside_polygon(self.polygon,probe)
                or not allow(self.pos,probe) or not fits(*footprint(probe))):
                continue
            candidate = self.pos+direction*(dt*speed)
            if allow(self.pos,candidate):
                self._side = sign
                self._stuck = 0.
                self.note = '绕行中'
                return candidate
        self.note = '前方受阻 · 等待通行'
        return None

    def tick(self,dt,grade,footprint,allow=None):
        self.note = ''
        self.speed = 0.
        self.requested[:] = 0.
        self.contact = False
        radius = self.radius(grade)
        if not radius:
            self.action = 'alert'
            self.vector[:] = 0.
            return
        dt = min(max(dt,0.),.12)
        distance = np.linalg.norm(self.pos)
        if self.plan=='idle' or (self.plan=='manual' and not self.vector.any()):
            self.action = 'idle'
            return
        target = self.goal
        if self.plan=='route':
            if allow is not None:
                target = np.array([min(radius,self.goal[0]),0.])
            if (distance>=radius-1.e-6 if allow is None else np.linalg.norm(target-self.pos)<1.e-6):
                self.key('home')
        retreat = distance>radius+1.e-7
        if not retreat and self.plan=='auto':
            if self.rest>0:
                self.rest -= dt
                return
            if np.linalg.norm(self.goal-self.pos)<1.e-5 or np.linalg.norm(self.goal)>radius:
                self.wander(radius)
                return
        self.action = 'idle'
        speed = .8
        if retreat or self.plan=='home':
            delta = -self.pos
            if distance<1.e-6:
                self.plan = 'idle'
        elif self.plan in ('route','auto'):
            delta = target-self.pos
            speed = 1.4 if self.plan=='route' else (.4 if np.linalg.norm(delta)<.7 else .8)
            if np.linalg.norm(delta)<1.e-6:
                self.plan = 'home'
        elif self.plan=='manual':
            delta = self.vector
        else:
            return
        length = np.linalg.norm(delta)
        if length<1.e-8 or dt<=0:
            return
        step = delta*min(1.,dt*speed/length)
        self.requested = step
        candidate = self.pos+step
        if not retreat and np.linalg.norm(candidate)>radius:
            candidate *= radius/np.linalg.norm(candidate)
        if allow is not None:
            if not retreat and self.plan in ('route','auto','home'):
                candidate = self._steer(delta,speed,dt,radius,footprint,allow)
                if candidate is None:
                    return
            elif not allow(self.pos,candidate):
                self.contact = True
                self.action = 'look'
                self.note = '前方受阻 · 已停下'
                return
        xy,size = footprint(candidate)
        before,old_size = footprint(self.pos)
        # After a camera pan the pet may already be outside the frame. Let it
        # walk back toward home if every hidden step reduces the violation.
        recovering = ((retreat or self.plan=='home') and size>0 and
                      view_margin(before,old_size)<view_margin(xy,size)<=0)
        if not inside_polygon(self.polygon,candidate) or not (fits(xy,size) or recovering):
            self.note = '接近边界 · 已停下'
            self.contact = True
            if self.plan=='route':
                self.key('home')
            elif self.plan=='auto':
                self.goal = np.zeros(2)
                self.rest = 1.
                self.action = 'look'
            return
        self.speed = float(np.linalg.norm(candidate-self.pos)/dt)
        if self.speed>1.e-6:
            self.heading = atan2(xy[1]-before[1],xy[0]-before[0])
            self.action = 'walk'
        self.pos = candidate
