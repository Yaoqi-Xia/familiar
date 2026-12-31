"""007-H. RGB-only sparse tracks and a local planar chart, independent of the pet."""
from pathlib import Path
import argparse
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
OUT = ROOT / "memory_20261228"
COUNTS = dict(pilot=32, train=1024, val=128, test=256, long=48, reg=128, reglong=32, unseen=32, trainlong=64)
IDENT = np.eye(3)
GRID = np.stack(np.meshgrid([95, 319, 543], [75, 180, 285]), -1).reshape(-1, 2)


def path(folder, i):
    return folder / f"group_{i:04d}.npz"


def source(split, i):
    if split.startswith("reg"):
        return path(ROOT / "data_g" / ("test" if split == "reg" else "long"), i)
    return path(ROOT / "data_h" / split, i)


def save(file, **args):
    import os
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(f".{os.getpid()}.part.npz")
    np.savez(tmp, **args)
    for attempt in range(10):
        try:
            tmp.replace(file)
            return
        except PermissionError:
            if attempt==9:
                raise
            time.sleep(.15*(attempt+1))


def transform(H, xy):
    a = xy @ H[:2,:2].T + H[:2,2]
    return a / np.maximum(xy @ H[2,:2,None] + H[2,2], .12)


def corners(gray):
    # Eight columns and four rows prevent a single texture from monopolizing the bank.
    small = cv2.resize(gray, (320,180), interpolation=cv2.INTER_AREA)
    s = cv2.cornerMinEigenVal(small, 5)[10:170]
    a = s.reshape(4,40,8,40).transpose(0,2,1,3).reshape(32,40,40)
    n = a[:,4:-4,4:-4].reshape(32,-1).argmax(1)
    i = np.arange(32)
    return (np.stack([40*(i%8)+n%32+4, 40*(i//8)+n//32+14],1)*2+.5).astype('f')


def fit(x, y):
    if len(x) < 6:
        return None
    # Reject severe perspective jumps. Fall back to a similarity on weak support.
    mat, mask = cv2.findHomography(x,y,cv2.RANSAC,2.2,maxIters=65,confidence=.98)
    if mat is not None and mask.sum() >= 10 and np.ptp(x[mask.ravel()>0],0).min()>108:
        if np.isfinite(mat).all() and 0.4 < np.linalg.det(mat) < 2.4 and np.abs(mat[2,:2]).max()<.00055:
            return mat
    affine, _ = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.4,maxIters=40)
    if affine is not None and .66 < np.linalg.det(affine[:,:2]) < 1.45:
        return np.vstack([affine,[0.,0.,1.]])
    return None


def match(a, b, x, hint=None):
    guess = None if hint is None else np.ascontiguousarray(hint,'f')
    y, valid, error = cv2.calcOpticalFlowPyrLK(
        a,b,x,guess,winSize=(21,21),maxLevel=2,
        flags=0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,12,.03),minEigThreshold=2.e-5)
    ok = (valid[:,0]>0)&(error[:,0]<23)&(y>4).all(1)&(y<[635,355]).all(1)
    mat = fit(x[ok],y[ok])
    if mat is None:
        return IDENT, np.zeros(len(x),bool), x.copy()
    keep = ok & (np.linalg.norm(transform(mat,x)-y,axis=1)<3)
    return (mat,keep,y) if keep.sum()>=6 else (IDENT,np.zeros(len(x),bool),x.copy())


class Chart:
    """Separate short and revisit charts. Neither receives a click, pose or action."""

    def __init__(self, rgb):
        self.t = 0
        self.prev = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.x = corners(self.prev)
        self.short = IDENT.copy()
        self.long = IDENT.copy()
        self.refs = []
        self.revisits = 0
        self.last_store = 0
        self.epoch = 0
        self.store()

    def store(self):
        thumb = cv2.resize(self.prev,(20,12),interpolation=cv2.INTER_AREA).astype('f')
        if len(self.refs)>=6:
            self.refs.pop(1)
        self.refs.append((self.t,self.prev,self.x,self.long,thumb))
        self.last_store = self.t

    def erase(self):
        # Keep current coordinate transforms, clear all historical key images.
        self.refs.clear()
        self.epoch = self.t
        self.store()

    def step(self, rgb):
        self.t += 1
        now = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        m, ok, y = match(self.prev,now,self.x)
        self.short = m @ self.short
        self.short = self.short/self.short[2,2] if self.short[2,2]>.1 else IDENT.copy()
        long = m @ self.long
        long = long/long[2,2] if long[2,2]>.1 else IDENT.copy()
        diff, age = 0.,0
        # Read a visual keyframe after three independent observations. Stored views
        # keep their unmodified patches. A query may not rewrite a keyframe.
        if self.t-self.epoch >= 3 and self.t%3==0:
            thumb = cv2.resize(now,(20,12),interpolation=cv2.INTER_AREA).astype('f')
            ref = min(self.refs, key=lambda r: np.abs(thumb-r[4]).mean())
            when, gray, x, prior, _ = ref
            hint = transform(long @ np.linalg.inv(prior),x)
            direct, inliers, seen = match(gray,now,x,hint)
            if inliers.sum()>=9 and np.ptp(x[inliers],0).min()>95:
                fresh = direct @ prior
                if fresh[2,2]>.12:
                    fresh = fresh/fresh[2,2]
                    d = np.linalg.norm(transform(fresh,GRID)-transform(long,GRID),axis=-1)
                    if np.median(d)<16 and d.max()<65:
                        diff = float(np.median(d))
                        age = self.t-when
                        self.revisits += int(age>=24)
                        long = fresh
        self.long = long
        # Current short memory plus retrieved view. Store appearance samples for learned
        # matching quality. No world coordinate, simulator pose or true label here.
        prev = self.x
        points = np.where(ok[:,None],y,prev)
        shade = self.prev[prev[:,1].astype(int),prev[:,0].astype(int)]/255.
        q = points.astype(int)
        change = now[q[:,1],q[:,0]]/255.-shade
        tracks = np.column_stack([prev,points,ok,shade,change]).astype('f')
        self.prev = now
        self.x = corners(now)
        if self.t-self.last_store>=18 and ok.sum()>=10 and self.t-self.epoch >= 3:
            self.store()
        return dict(short=self.short, long=self.long, delta=m, tracks=tracks,
                    info=np.array([ok.mean(),diff,age,self.revisits],dtype='f'))


def extract(rgb, erase=False):
    bank = Chart(rgb[0])
    rows = []
    for t, f in enumerate(rgb[1:],1):
        if erase and t==len(rgb)//2+1:
            bank.erase()
        rows.append(bank.step(f))
    return {k:np.stack([r[k] for r in rows]).astype('f') for k in rows[0]}


def process(args):
    folder,split,i = args
    target = path(folder/'tracks'/split,i)
    if target.exists():
        return
    cv2.setNumThreads(1)
    with np.load(source(split,i)) as data:
        rgb = data['rgb']
    rows = extract(rgb)
    if split=='test':
        other = extract(rgb,True)
        for k in ('long','info'):
            rows['erase_'+k] = other[k]
    save(target,**rows)


def main():
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--splits',nargs='+',default=list(COUNTS))
    a=p.parse_args()
    start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for split in a.splits:
            pending=set(range(COUNTS[split]))
            futures={}
            while pending or futures:
                for future in list(futures):
                    if future.done():
                        future.result()
                        i=futures.pop(future)
                        if i%64==0 or not (pending or futures):
                            print(split,i,'remain',len(pending)+len(futures),round(time.time()-start,1),flush=True)
                for i in sorted(pending):
                    if len(futures)>=a.workers*2:
                        break
                    if source(split,i).exists():
                        pending.remove(i)
                        futures[pool.submit(process,(a.out,split,i))]=i
                time.sleep(.15 if futures else 1)


if __name__=='__main__':
    main()
