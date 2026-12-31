"""007-M. A frozen E3 query on a specified desk point, with no state feedback."""
import cv2
import numpy as np
import torch
if __package__:
    from . import refiner_e, tracks_h, vision_g
else:
    import refiner_e, tracks_h, vision_g

# Evidence columns. The first two columns are the unweighted shift in original pixels.
DX,DY,CONF,MARGIN,STD,FB,VALID = range(7)
POLICIES = (
    dict(conf=.8,margin=1.,texture=8.,fb=2.,limit=12.),
    dict(conf=.8,margin=2.,texture=8.,fb=2.,limit=8.),
    dict(conf=.9,margin=3.,texture=10.,fb=1.5,limit=6.),
    dict(conf=.7,margin=.5,texture=6.,fb=2.,limit=12.),
)
BATCH = 48


def load(device='cuda'):
    if vision_g.body_f.digest(vision_g.E3)!=vision_g.E_HASH:
        raise ValueError('E3 hash mismatch')
    model = refiner_e.Refiner()
    model.load_state_dict(torch.load(vision_g.E3,map_location='cpu',weights_only=True))
    return model.requires_grad_(False).eval().to(device,memory_format=torch.channels_last)


def inside(p, pad=0.):
    return ((p>=pad) & (p<=np.array([639.,359.])-pad)).all(-1)


def crop(image, point, size):
    return cv2.getRectSubPix(image,(size,size),(float(point[0]),float(point[1])))


def project(chart, first):
    v = chart[:,:2]@first + chart[:,2]
    if v[2]<=.18:
        return np.array([-1.,-1.])
    return v[:2]/v[2]


class History:
    """Track eligibility after serving the current frame. Never store a matched pixel."""
    def __init__(self):
        self.index = 0
        self.chart = np.eye(3)
        self.grid = tracks_h.GRID

    def update(self,t,now,chart,support,xy,reference_xy):
        if t-self.index<15 or support<10 or not inside(xy,32.):
            return False
        grid = tracks_h.transform(chart,tracks_h.GRID)
        if inside(reference_xy,48.) and np.median(np.linalg.norm(grid-self.grid,axis=1))<32.:
            return False
        if cv2.meanStdDev(crop(now,xy,64))[1][0,0]<8.:
            return False
        self.index = t
        self.chart = chart.astype(float,copy=True)
        self.grid = grid
        return True


def query(net, small, large, reverse=False):
    device = net.grid.device
    def tensor(images):
        return torch.as_tensor(np.stack(images),device=device)
    values = net(tensor(small),tensor(large))
    logits,shift,logit = values
    if reverse:
        return shift.cpu().numpy()
    high,which = logits.max(1)
    distance = (net.grid[None]-net.grid[which,None]).abs().amax(-1)
    other = logits.masked_fill(distance<=8,-torch.inf).amax(1)
    return torch.cat([shift,logit.sigmoid()[:,None],(high-other)[:,None]],1).cpu().numpy()


def prior(e, policy):
    return ((e[:,VALID]>0)&(e[:,CONF]>=policy['conf'])&(e[:,MARGIN]>=policy['margin'])&
            (e[:,STD]>=policy['texture'])&(np.linalg.norm(e[:,:2],axis=1)<=policy['limit']))


@torch.inference_mode()
def evidence(net, frames, current, refs, points, centers, policies=POLICIES):
    """Batched independent queries. Every pair uses one earlier image and its current image."""
    if not np.all((refs>=0)&(refs<current)):
        raise ValueError('Reference must precede search')
    out = np.zeros((len(current),7),np.float32)
    out[:,FB] = 1.e4
    valid = np.flatnonzero(inside(points,31.5)&inside(centers))
    calls = 0
    for start in range(0,len(valid),BATCH):
        ix = valid[start:start+BATCH]
        small = [crop(frames[refs[k]],points[k],64) for k in ix]
        large = [crop(frames[current[k]],centers[k],160) for k in ix]
        out[ix,:4] = query(net,small,large)
        out[ix,STD] = [cv2.meanStdDev(img)[1][0,0] for img in small]
        out[ix,VALID] = 1
        calls += 1
    if policies:
        # Only candidates passing at least one fixed screen can require a reverse read.
        keep = np.logical_or.reduce([prior(out,p) for p in policies])
        proposed = centers + out[:,:2]
        good = np.flatnonzero(keep & inside(proposed,31.5))
        for start in range(0,len(good),BATCH):
            ix = good[start:start+BATCH]
            small = [crop(frames[current[k]],proposed[k],64) for k in ix]
            large = [crop(frames[refs[k]],points[k],160) for k in ix]
            back = query(net,small,large,reverse=True)
            out[ix,FB] = np.linalg.norm(back,axis=1)
            calls += 1
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite E3 evidence')
    return out,calls


def output(center,e,policy):
    step = e[:,:2]*e[:,CONF,None]
    if policy is None:
        accepted = (e[:,VALID]>0)&(np.linalg.norm(step,axis=1)>.01)
        return center+step,accepted
    accepted = prior(e,policy)&(e[:,FB]<=policy['fb'])
    return center+step*accepted[:,None],accepted


class Live:
    """Single-stream inference. At most two historical images plus the current one."""
    def __init__(self,net,gray0,policy,arm='D'):
        self.net,self.first,self.recent = net,gray0.copy(),None
        self.policy,self.arm = policy,arm
        self.history = History()
        self.t = self.calls = self.accepted = 0
        self.last_ref = 0

    def step(self,gray,first_xy,raw_xy,chart,support):
        self.t += 1
        idx = self.history.index
        ref_xy = project(self.history.chart,first_xy) if idx else first_xy
        def read(img,pt):
            policy = None if self.arm=='B' else self.policy
            center = np.asarray(raw_xy,dtype='f')[None]
            e,count = evidence(self.net,[img,gray],np.array([1]),np.array([0]),
                               np.asarray(pt)[None],center,[policy] if policy else ())
            self.calls += count
            xy,accepted = output(center,e,policy)
            return xy[0],accepted[0]
        self.last_ref = 0
        if self.arm=='R' and idx:
            answer,ok = read(self.recent,ref_xy)
            self.last_ref = idx
        else:
            answer,ok = read(self.first,first_xy)
            if self.arm=='D' and not ok and idx:
                answer,ok = read(self.recent,ref_xy)
                self.last_ref = idx
        self.accepted += int(ok)
        if self.arm in ('R','D') and self.history.update(self.t,gray,chart,support,raw_xy,ref_xy):
            self.recent = gray.copy()
        return answer
