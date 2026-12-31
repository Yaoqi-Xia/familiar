"""Frozen M6-D observation and projection. No routing or rendering dependencies."""
from importlib import import_module
import math
import cv2
import numpy as np
import torch

exp = 'experiments.007_spatial_memory.'
bench = import_module(exp+'benchmark_m6')
geo = import_module(exp+'scale_i')
view = import_module(exp+'view_m5')


def translate(xy):
    h = np.eye(3)
    h[:2,2] = xy
    return h


def tracking_grade(support,age,weak_seconds,texture,anchor,established):
    """Conservative provisional motion gates. These are not calibrated probabilities."""
    x,y = anchor
    edge = min(x,639-x,y,359-y)
    if edge<0 or weak_seconds>.45 or not math.isfinite(edge):
        return 'lost'
    if edge<18 or support<6 or texture<6 or age>5:
        return 'poor'
    if not established or support<11 or age>1.5 or edge<46:
        return 'fair'
    return 'good'


class Localizer:
    @torch.inference_mode()
    def __init__(self):
        bench.vision_g.prepare()
        if not torch.cuda.is_available():
            raise RuntimeError('Frozen M6-D requires the CUDA runtime')
        self.stream = bench.Stream()
        # Capture the same CUDA graph before opening a camera. No optimizer exists.
        self.stream.initialize(np.zeros((1,126,224,3),np.uint8))

    @torch.inference_mode()
    def reset(self,rgb,xy,t):
        self.click = np.asarray(xy,dtype=float)
        self.stream.reset(rgb,self.click)
        self.desk = self.stream.desk
        self.initial = geo.projection(self.desk.m.ravel())@translate(self.desk.position_l)
        self.chart = np.eye(3)
        self.wide = self.chart
        self.offset = np.zeros(2)
        self.motion = np.zeros(2)
        self.valid = False
        self.support = 32
        self.texture = int(self.stream.bank.texture.sum())
        self.start = self.stamp = self.confirm_time = float(t)
        self.weak = 0.
        self.accepted_count = 0
        self.latest = self.output(self.click,self.click,self.click)
        return self.latest

    def matrix(self):
        return translate(self.offset)@self.chart@self.initial

    def observe(self,rgb,t):
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        _,_,chart,self.support = self.desk.step(gray,np.zeros(2))
        self.chart = chart.astype('f').astype(float)
        self.wide,self.valid = self.stream.bank.step(gray,self.chart)
        self.weak = self.weak+max(0.,t-self.stamp) if self.support<6 else 0.
        self.stamp = float(t)
        anchor = view.transform(self.chart,self.click)+self.offset
        return tracking_grade(self.support,t-self.confirm_time,self.weak,self.texture,anchor,
                              self.stream.filter.trusted is not None)

    def locate(self,motion):
        """Consume an absolute logical position relative to this placement exactly once per frame."""
        self.motion = np.asarray(motion,float).copy()
        h = self.initial
        v = h[:,:2]@self.motion+h[:,2]
        first = geo.CENTER+(v[:2]-geo.CENTER*v[2])/max(.2,v[2])
        raw = view.transform(self.chart,first)
        direct = view.transform(self.wide,first) if self.valid else raw
        final = self.stream.filter.step(first,raw,self.chart,self.wide,self.valid)
        self.offset = final-raw
        if self.stream.filter.confirmed:
            self.confirm_time = self.stamp
        self.accepted_count += int(self.valid)
        self.latest = self.output(raw,direct,final)
        return self.latest

    def output(self,a,w,d):
        h = self.matrix()
        home = view.transform(self.chart,self.click)+self.offset
        age = self.stamp-self.confirm_time
        quality = tracking_grade(self.support,age,self.weak,self.texture,home,
                                 self.stream.filter.trusted is not None)
        try:
            size = float(geo.local_scale(h,self.motion))
            if not 3.<size<180.:
                quality = 'lost'
        except ValueError:
            size,quality = 24.,'lost'
        ref = self.stream.bank
        points = geo.project(self.chart,ref.points[ref.texture].astype(float))
        points = points[((points>=0)&(points<=[639.,359.])).all(1)]
        return dict(A=a.tolist(),W=w.tolist(),D=d.tolist(),x=float(d[0]),y=float(d[1]),
                    home=home.tolist(),size=float(np.clip(size,3,180)),quality=quality,
                    refs=self.texture,inliers=self.support,age=float(age),
                    accepted=bool(self.valid),confirmed=bool(self.stream.filter.confirmed),
                    points=points.round(1).tolist())

    def footprint(self,xy):
        h = self.matrix()
        p = np.asarray(xy,float)
        v = h[:,:2]@p+h[:,2]
        if v[2]<.2:
            return np.array([-1.e4,-1.e4]),1.e4
        return v[:2]/v[2],float(geo.local_scale(h,p))

    def overlay(self,coords):
        if not len(coords):
            return []
        return view.transform(self.matrix(),np.asarray(coords,float)).round(2).tolist()


def inverse_points(matrix,points):
    return geo.project(np.linalg.inv(matrix),np.asarray(points,float))
