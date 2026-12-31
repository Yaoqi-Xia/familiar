"""007-P paired RGB scenes and swept-disk transition labels.

Desk +y is away. A positive angle turns left from +y. Commands and realized
translation are in the pre-action body frame (right, forward), in lengths.
The renderer never draws the logical body. Geometry is for simulation only.
"""
from math import cos, hypot, pi, sin, sqrt

import cv2
import mujoco as mj
import numpy as np

from .scene_o import Prop, Scene


CASES = ('plane','high','low','gap','multiple','edge','dynamic','camera')
BASE = {'train':917000,'val':919000,'test':920000}
LIMIT = {'train':1024,'val':128,'test':256}
STEPS = 48
R = .5
TURN = pi/12
SPEED = .25


def _circle(x,y,u,v,r):
    dot = x*u+y*v
    if dot >= 0:
        return 2.
    a = u*u+v*v
    c = x*x+y*y-r*r
    disc = dot*dot-a*c
    if disc<=0:
        return 2.
    return max(0.,c/(-dot+sqrt(disc)))


def _obstacle(x,y,u,v,p):
    """Entry into a rectangle expanded by an exact circular margin, or a circle."""
    x -= p.x
    y -= p.y
    if p.round:
        return _circle(x,y,u,v,p.rx+R)
    if abs(x)>p.rx+R+abs(u) or abs(y)>p.ry+R+abs(v):
        return 2.
    best = 2.
    for w,h,a,b,ra,rb in ((x,y,u,v,p.rx,p.ry),(y,x,v,u,p.ry,p.rx)):
        if a*w<0. and abs(w)>=ra+R-1.e-9:
            t = (abs(w)-ra-R)/abs(a)
            if t<best and abs(h+t*b)<=rb:
                best = max(0.,t)
    for dx in (-p.rx,p.rx):
        for dy in (-p.ry,p.ry):
            best = min(best,_circle(x-dx,y-dy,u,v,R))
    return best


def clear(x,y,p):
    if p.round:
        return hypot(x-p.x,y-p.y)>=p.rx+R-1.e-7
    return hypot(max(abs(x-p.x)-p.rx,0.),max(abs(y-p.y)-p.ry,0.))>=R-1.e-7


def transition(state,command,bounds,props):
    """Clip to the first obstacle/edge. The disk can rotate even at contact."""
    x,y,theta = map(float,state)
    a,b,turn = map(float,command)
    c,s = cos(theta),sin(theta)
    u,v = c*a-s*b,s*a+c*b
    edge = 2.
    left,right,near,far = bounds
    for coord,vel,lo,hi in ((x,u,left,right),(y,v,near,far)):
        if abs(vel)>1.e-12:
            edge = min(edge,((hi-R if vel>0. else lo+R)-coord)/vel)
    obj = min((_obstacle(x,y,u,v,p) for p in props),default=2.)
    distance = min(obj,edge)
    fraction = max(0.,distance-1.e-5) if distance<1. else 1.
    return ((x+fraction*u,y+fraction*v,theta+turn),
            (a*fraction,b*fraction,turn,float(obj<=edge and obj<1.),float(edge<obj and edge<1.)))


class SceneP(Scene):
    """New seeds, balanced case assignment and a single click per camera sequence."""
    def __init__(self,split,index,studio=None):
        if not 0<=index<LIMIT[split]:
            raise ValueError('scene index out of split')
        self.seed = BASE[split]+index
        self.index = index
        self.case = CASES[index%len(CASES)]
        rng = np.random.default_rng(self.seed)
        u = rng.uniform
        self._shared = studio is not None
        self.studio = studio
        self._cache = {}
        self.fovy = u(42.,58.)
        f = 180./np.tan(np.deg2rad(self.fovy)/2.)
        self.K = np.array([[f,0.,319.5],[0.,f,179.5],[0.,0.,1.]])
        self.pitch = np.deg2rad(u(22.,52.))
        self.yaw = np.deg2rad(u(-4.,4.))
        self.distance = u(.62,.95)
        self.length_m = 24.*self.distance/(f*sqrt(cos(self.pitch)))
        self.target = np.array([u(-1.4,1.4),u(-1.15,1.15),0.])
        self.direction = rng.choice([-1,1])
        self.click = self._view(0)[2][:2,2].copy()
        self.surface = rng.choice(['wood','stone','stripes','plain','glossy'],p=[.45,.40,.06,.06,.03])
        self.bounds = [-u(7.,13.),u(7.,13.),-u(4.5,7.5),u(6.,11.)]
        self.props = []
        # Near edges in several families prevent the absence of a prop becoming an edge cue.
        side = int(rng.integers(4))
        if self.case=='edge' or (self.case!='plane' and rng.random()<.42):
            self.bounds[side] = (-1 if side%2==0 else 1)*u(1.2,3.6)
        for attempt in range(100):
            if attempt==50:
                self.bounds = [-8.,8.,-6.,8.]
            self.props = self._layout(rng)
            if all(clear(0.,0.,p) and self.bounds[0]<p.x-p.rx and p.x+p.rx<self.bounds[1]
                   and self.bounds[2]<p.y-p.ry and p.y+p.ry<self.bounds[3] for p in self.props):
                break
        else:
            raise RuntimeError('cannot place props away from the click')
        self.bounds = np.asarray(self.bounds)
        self.frame_index = np.zeros(STEPS+1,np.int16)
        if self.case=='dynamic':
            self.frame_index[12:32] = 1
        elif self.case=='camera':
            self.frame_index = np.minimum(np.arange(STEPS+1)//8,5).astype(np.int16)
        self.blur = float(u(.4,1.25)) if rng.random()<.28 else 0.
        self.noise = float(u(0.,3.))
        self.gain = float(u(.85,1.14))

    def _layout(self,rng):
        if self.case in ('edge','plane'):
            return []
        u = rng.uniform
        angle = u(-pi,pi)
        r = u(.46,.99)
        distance = r+R+u(.24,2.9)
        x,y = distance*cos(angle),distance*sin(angle)
        if self.case=='gap':
            x = distance*rng.choice([-1.,1.])
            gap = u(.44,.97) if (self.index//8)%2 else u(1.15,2.12)
            return [Prop(x,(r+.5*gap)*d,r,r,u(.5,2.3),True) for d in (-1,1)]
        h = u(.13,.48) if self.case=='low' else u(.63,2.15)
        props = [Prop(x,y,r,r,h,True) if self.case!='low' and rng.random()<.72
                 else Prop(x,y,r,u(.5,1.),h)]
        if self.case in ('multiple','camera'):
            props.append(Prop(-x,-y,u(.47,1.),u(.42,.9),u(.18,1.2)))
        return props

    def _view(self,k):
        p,a,d = self.pitch,self.yaw,self.distance
        aim = self.target.copy()
        if self.case=='camera':
            phase = k*2*pi/6.
            p += .055*sin(phase)
            a += .075*self.direction*sin(phase)
            d *= 1.+.045*sin(phase)
            aim += [.49*self.direction*sin(phase),.23*sin(2*phase),0.]
        right = np.array([cos(a),sin(a),0.])
        back = np.array([sin(p)*sin(a),-sin(p)*cos(a),cos(p)])
        eye = aim*self.length_m+d*back
        cv = np.stack((right,np.cross(right,back),-back))
        h = self.K@np.column_stack((cv[:,:2]*self.length_m,-cv@eye))
        return eye,cv,h/h[2,2]

    def key(self,step):
        return int(self.frame_index[step])

    def visible_props(self,t):
        return [] if self.case=='dynamic' and not self.key(t) else self.props

    def observation(self,key):
        model,d,renderer = self.studio.model,self.studio.data,self.studio.renderer
        eye,cv,h = self._view(key)
        model.cam_pos[0] = eye
        mj.mju_mat2Quat(model.cam_quat[0],(cv.T*[1.,-1.,-1.]).flatten())
        if self.case=='dynamic':
            model.geom('p0').rgba[3] = key
        mj.mj_forward(model,d)
        renderer.update_scene(d,camera=0)
        rgb = renderer.render()
        if self.blur:
            rgb = cv2.GaussianBlur(rgb,(5,5),self.blur)
        noise = np.random.default_rng([self.seed,key,2]).standard_normal(rgb.shape[:2],dtype=np.float32)
        return np.clip(rgb.astype(np.float32)*self.gain+self.noise*noise[:,:,None],0.,255.).astype(np.uint8),h


def _segment(scene,t,state,rng):
    x,y,theta = state
    left,right,near,far = scene.bounds
    sides = [(x-left,pi),(right-x,0.),(y-near,-pi/2),(far-y,pi/2)]
    dist,side = min(sides)
    available = scene.visible_props(t)
    if rng.random()<.17:
        return 0.,0.,float(rng.choice([-TURN,0.,TURN]))
    if dist<3.4 and (not available or rng.random()<.46) and rng.random()<.73:
        direction = side+rng.uniform(-.72,.72)
    elif available and rng.random()<.70:
        p = available[rng.integers(len(available))]
        direction = np.arctan2(p.y-y,p.x-x)+rng.uniform(-.48,.48)
    elif hypot(x,y)>3.7:
        direction = np.arctan2(-y,-x)+rng.uniform(-.7,.7)
    else:
        direction = rng.uniform(-pi,pi)
    speed = float(rng.choice([SPEED,rng.uniform(.08,SPEED)],p=[.72,.28]))
    turn = rng.uniform(-TURN,TURN) if rng.random()<.47 else 0.
    return speed*cos(direction-theta),speed*sin(direction-theta),turn


def samples(scene):
    rng = np.random.default_rng([scene.seed,3])
    pos = np.empty((4,49,3),float)
    action = np.empty((4,48,3),float)
    outcome = np.empty((4,48,5),float)
    for k in range(4):
        for attempt in range(100):
            pos[k,0] = 0.,0.,rng.uniform(-pi,pi)
            refresh = 0
            for t in range(STEPS):
                if t==12 and scene.case=='dynamic' and not clear(*pos[k,t,:2],scene.props[0]):
                    break
                if t==refresh:
                    command = _segment(scene,t,pos[k,t],rng)
                    refresh += int(rng.integers(2,10))
                action[k,t] = command
                pos[k,t+1],outcome[k,t] = transition(pos[k,t],command,scene.bounds,scene.visible_props(t))
            else:
                break
        else:
            raise RuntimeError('unable to schedule non-overlapping insertion')
    ids,commands,targets = [],[],[]
    for k in range(4):
        hits = np.flatnonzero(outcome[k,:,3:].sum(-1)>0.)
        a = int(rng.choice(hits)) if len(hits) else int(rng.integers(STEPS))
        for t in (a,int(rng.choice(np.delete(np.arange(STEPS),a)))):
            ids.append([k,t])
            angle = float(rng.uniform(-pi,pi))
            directions = [angle+j*pi/3 for j in range(6)]
            branches = [(0.,0.,0.),(0.,0.,TURN),(0.,0.,-TURN)]
            branches.extend((SPEED*cos(d),SPEED*sin(d),float(rng.choice([0.,0.,TURN,-TURN])))
                            for d in directions)
            commands.append(branches)
            targets.append([transition(pos[k,t],u,scene.bounds,scene.visible_props(t))[1] for u in branches])
    return dict(pos=pos.astype('f'),action=action.astype('f'),outcome=outcome.astype('f'),
                branch_index=np.asarray(ids,np.int32),branch_action=np.asarray(commands,'f'),
                branch_outcome=np.asarray(targets,'f'))
