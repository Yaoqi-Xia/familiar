"""007-O local 2.5D support and motion constraints.

Only current camera geometry and a tracker projection enter this module. Each
grid point represents center + .25 * (column - 48, row - 48) in desk lengths.
The six channels are height (L), slope (degrees), local roughness (L), binary
occupancy, quality and observed. Unknown grid values are zero with observed=0.
"""
import math

import cv2
import numpy as np


SIZE = 96
MID = SIZE // 2
STEP = .25
CLEARANCE = .65
MAX_AGE = .75
LEVEL = .1
MAX_SLOPE = 15.
COS_SLOPE = math.cos(math.radians(MAX_SLOPE))


def _footprint():
    # Distance to the nearest unsafe cell edge, including partial intersections.
    d = np.maximum(np.abs(np.arange(-3,4))-.5,0.)*STEP
    return (np.hypot(d[:,None],d[None,:])<=CLEARANCE).astype('uint8')


def _plane(depth,K,H,first):
    """Seed a robust camera-space fit on the clicked support, not the largest wall."""
    h,w = depth.shape
    fx,fy = K[0,0],K[1,1]
    cx,cy = K[:2,2]
    center = H[:2,2]/H[2,2]
    if not (2<center[0]<w-3 and 2<center[1]<h-3):
        raise ValueError('origin outside frame')
    # Use the chart for neighborhood sampling and a weak orientation prior.
    cam = np.linalg.solve(K,H)
    expected = np.cross(cam[:,0],cam[:,1])
    expected /= np.linalg.norm(expected)
    if expected @ cam[:,2] > 0:
        expected = -expected
    a = np.arange(-20,21)*STEP
    xy = np.stack(np.meshgrid(a,a),axis=-1).reshape(-1,2)
    r2 = np.sum(xy*xy,axis=1)
    q = xy @ H[:,:2].T + H[:,2]
    uv = np.rint(q[:,:2]/np.maximum(.1,q[:,2:]))
    keep = (q[:,2]>.1)&(r2<25)&(uv>=0).all(1)&(uv<[w,h]).all(1)
    x,y = uv[keep].astype(int).T
    z = depth[y,x]
    good = np.isfinite(z)&(z>0.)
    z,x,y,r2 = z[good],x[good],y[good],r2[keep][good]
    inner = r2<=CLEARANCE**2
    if len(z)<80 or (first and inner.sum()<17):
        raise ValueError('insufficient depth around origin')
    xyz = np.column_stack((z*(x-cx)/fx,z*(y-cy)/fy,z))
    # A projected area-equivalent L in camera units at the origin.
    ray = cam[:,2]/H[2,2]
    area = abs(np.linalg.det(H)/H[2,2]**3)/(fx*fy)
    scale = np.median(z[inner] if inner.any() else z)*math.sqrt(area/max(.15,-expected@ray))
    if not math.isfinite(scale) or scale<=0.:
        raise ValueError('invalid scale')
    xyz /= scale
    rng = np.random.default_rng(707)
    p,b,c = xyz[rng.integers(len(z),size=(3,72))]
    n = np.cross(b-p,c-p)
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-8)
    n *= np.where(n@expected<0.,-1.,1.)[:,None]
    ok = (n@expected>.5)&(n@ray<-.12)
    if not ok.any():
        raise ValueError('incompatible surface orientation')
    n,p = n[ok],p[ok]
    d = -np.einsum('ij,ij->i',n,p)
    # Einsum keeps this tiny, skinny product off the multi-threaded BLAS path.
    dist = np.einsum('ij,kj->ik',xyz,n)+d
    weights = 1./(1.+r2/9.)
    if first:
        weights[inner] *= 12.
    residual = np.maximum(0.,1.-(dist/.15)**2)
    best = np.einsum('ij,i->j',residual,weights).argmax()
    n,d = n[best],d[best]
    for _ in range(3):
        distances = xyz@n+d
        score = weights*np.maximum(0.,1.-(distances/.15)**2)**2
        if score.sum()<25:
            raise ValueError('weak plane consensus')
        centroid = (score@xyz)/score.sum()
        offset = xyz-centroid
        n = np.linalg.eigh((offset.T*score)@offset)[1][:,0]
        if n@expected<0:
            n = -n
        d = -n@centroid
    incidence = -n@ray
    if d<=0 or incidence<.12 or n@expected<.5:
        raise ValueError('unreliable plane orientation')
    unit = d*scale/incidence*math.sqrt(area/incidence)
    inlier = np.abs(xyz@n+d)*scale<=LEVEL*unit
    if inlier.sum()<max(64,.20*len(z)) or (first and inlier[inner].mean()<.80):
        raise ValueError('ambiguous support at origin')
    return np.r_[n,d*scale],float(unit)


class SpatialMap:
    """Serial update on completed geometry frames. Times are image capture seconds."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.grid = np.zeros((SIZE,SIZE,6),np.float32)
        self.center = np.zeros(2)
        self.walkable = np.zeros((SIZE,SIZE),bool)
        self._blocked = np.zeros((SIZE,SIZE),np.uint8)
        self._footprint = _footprint()
        self.stamp = -math.inf
        self._last = -math.inf
        self.valid = False
        self.reason = 'awaiting geometry'
        self.unit = 0.
        self.plane = np.zeros(4)
        self.heights = np.full((360,640),np.nan,np.float32)
        self.support = np.zeros((360,640),bool)

    def _invalidate(self,reason):
        self.valid = False
        self.walkable.fill(False)
        self.grid.fill(0.)
        self.support.fill(False)
        self.heights.fill(np.nan)
        self.reason = reason
        return False

    def expire(self,now):
        """Fail closed between observations. A stale frame cannot authorize movement."""
        if self.valid and (not math.isfinite(now) or now-self.stamp>MAX_AGE):
            return self._invalidate('stale geometry')
        return self.valid

    def update(self,depth,K,H,pos,t,normal=None):
        """Fit a support plane using pixel intrinsics and the capture-time L-to-image map."""
        if not math.isfinite(t) or t<=self._last:
            return False
        self._last = t
        depth = np.asarray(depth,np.float32)
        pos = np.asarray(pos,float)
        K,H = np.asarray(K,float),np.asarray(H,float)
        if (depth.ndim!=2 or K.shape!=(3,3) or H.shape!=(3,3) or pos.shape!=(2,)
            or not np.isfinite(K).all() or not np.isfinite(H).all() or not np.isfinite(pos).all()
            or K[0,0]<=0 or K[1,1]<=0 or H[2,2]<=0 or abs(np.linalg.det(H))<1.e-9):
            return self._invalidate('invalid projection')
        if normal is not None and normal.shape!=depth.shape+(3,):
            return self._invalidate('invalid normals')
        H = H/H[2,2]
        try:
            plane,scale = _plane(depth,K,H,self.unit==0.)
        except (ValueError,np.linalg.LinAlgError) as exc:
            return self._invalidate(str(exc))
        if self.unit and not .65<=scale/self.unit<=1.45:
            return self._invalidate('inconsistent scale')
        if t-self.stamp<=MAX_AGE and plane[:3]@self.plane[:3]<.85:
            return self._invalidate('plane changed too fast')
        self.plane = plane
        if not self.unit:
            self.unit = scale
        self._observe(depth,K,normal)
        self._integrate(H,K,depth,pos,t)
        self.valid = True
        self.stamp = t
        self.reason = '' if self.walkable.any() else 'insufficient clearance'
        return True

    def _observe(self,depth,K,normal):
        h,w = depth.shape
        nx,ny,nz,d = self.plane.astype('f')
        fx,fy,cx,cy = np.asarray([K[0,0],K[1,1],K[0,2],K[1,2]],'f')
        x = (np.arange(w,dtype='f')-cx)/fx
        y = (np.arange(h,dtype='f')-cy)/fy
        incidence = (x*nx+nz)+(y*ny)[:,None]
        good = np.isfinite(depth)&(depth>0.)
        heights = (np.where(good,depth,0.)*incidence+d)/self.unit
        heights[~good] = np.nan
        self.heights = heights
        self.support = (np.abs(heights)<=LEVEL)&(incidence<-.12)
        self._cosine = None
        if normal is not None:
            vectors = np.asarray(normal,np.float32)
            cosine = np.abs(np.einsum('ijk,k->ij',vectors,self.plane[:3].astype('f')))
            length = np.sqrt(np.einsum('ijk,ijk->ij',vectors,vectors))
            cosine /= np.maximum(length,1.e-6)
            cosine[~np.isfinite(cosine)] = 0.
            self._cosine = np.minimum(cosine,1.)
            self.support &= cosine>=COS_SLOPE

    def _drop_obstacles(self,depth,K,H):
        """Drop raised 3D samples vertically to the support. Their image pixels
        also hide the floor behind them. Keep that occluded area unavailable.
        """
        step = 3
        elevated = self.heights[::step,::step]
        y,x = np.nonzero((elevated>LEVEL)&(elevated<12.))
        if not len(x):
            return
        h = elevated[y,x]
        x,y = x*step,y*step
        z = depth[y,x]
        nx,ny,nz = self.plane[:3]
        fx,fy,cx,cy = K[0,0],K[1,1],K[0,2],K[1,2]
        u = (x-cx)*z/fx - h*self.unit*nx
        v = (y-cy)*z/fy - h*self.unit*ny
        zz = z-h*self.unit*nz
        q = np.linalg.inv(H)@K
        a,b,c = (q[:,0,None]*u+q[:,1,None]*v+q[:,2,None]*zz)
        valid = c>1.e-6
        c = np.maximum(c,1.e-6)
        col = np.rint((a/c-self.center[0])/STEP)+MID
        row = np.rint((b/c-self.center[1])/STEP)+MID
        valid &= (col>=0)&(row>=0)&(col<SIZE)&(row<SIZE)
        ii,jj = row[valid].astype(int),col[valid].astype(int)
        np.maximum.at(self.grid[:,:,0],(ii,jj),h[valid])
        self.grid[ii,jj,3] = 1.
        self.grid[ii,jj,4] = .75
        self.grid[ii,jj,5] = 1.

    def _integrate(self,H,K,depth,pos,t):
        center = np.rint(pos/STEP)*STEP
        dx,dy = (self.center-center)/STEP
        if t-self.stamp>MAX_AGE:
            self._blocked.fill(0)
        elif dx or dy:
            self._blocked = cv2.warpAffine(self._blocked,np.array([[1.,0.,dx],[0.,1.,dy]]),
                                           (SIZE,SIZE),flags=cv2.INTER_NEAREST)
        self.center = center
        # 3 x 3 samples inside each desk cell. Never interpolate through a depth edge.
        base = center-STEP*(MID+1/3)
        sample = H@np.array([[STEP/3,0,base[0]],[0,STEP/3,base[1]],[0,0,1.]])
        def warp(image,border):
            return cv2.warpPerspective(image,sample,(3*SIZE,3*SIZE),
                flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderValue=border)
        axis = np.arange(3*SIZE)
        z = sample[2,0]*axis+(sample[2,1]*axis[:,None]+sample[2,2])
        dense = warp(self.heights,np.nan)
        dense[z<.1] = np.nan
        seen = np.isfinite(dense)
        dense[~seen] = 0.
        cells = dense.reshape(SIZE,3,SIZE,3)
        count = seen.reshape(SIZE,3,SIZE,3).sum((1,3))
        height = cells.sum((1,3))/np.maximum(count,1)
        rough = np.sqrt(np.maximum(0.,(cells**2).sum((1,3))/np.maximum(count,1)-height**2))
        peak = cells.max((1,3))
        low = cells.min((1,3))
        rise = np.hypot(dense[1::3,2::3]-dense[1::3,::3],
                        dense[2::3,1::3]-dense[::3,1::3])
        slope = np.degrees(np.arctan(rise/(2*STEP/3)))
        if self._cosine is not None:
            cosine = warp(self._cosine,0.)[1::3,1::3]
            slope = np.degrees(np.arccos(cosine))
        self.grid[:,:,0] = height
        self.grid[:,:,1] = np.where(count>0,slope,0.)
        self.grid[:,:,2] = rough
        self.grid[:,:,3] = peak>LEVEL
        self.grid[:,:,4] = count/9.*np.exp(-rough/.12)
        self.grid[:,:,5] = count>0
        self._drop_obstacles(depth,K,H)
        # A newly occupied cell closes immediately. Reopen only after two
        # consecutive clear observations. Unknown never counts as a clear view.
        clear = (count==9)&(low>=-LEVEL)&(slope<=MAX_SLOPE)&(rough<.08)
        hit = self.grid[:,:,3]>0
        self._blocked[hit|(~clear&(self._blocked>0))] = 2
        self._blocked[~hit&clear&(self._blocked>0)] -= 1
        self.grid[:,:,3] = self._blocked>0
        free = clear&(self._blocked==0)
        eroded = cv2.erode(free.astype('uint8'),self._footprint,
                           borderType=cv2.BORDER_CONSTANT,borderValue=0)
        if eroded[MID,MID]:
            cv2.floodFill(eroded,None,(MID,MID),2,flags=4)
        self.walkable = eroded==2

    def allow(self,start,end):
        """Supercover traversal. Corner cuts through unsafe neighbors are forbidden."""
        if not self.valid:
            return False
        a = (np.asarray(start)-self.center)/STEP+MID+.5
        b = (np.asarray(end)-self.center)/STEP+MID+.5
        if not (0<=a[0]<SIZE and 0<=a[1]<SIZE and 0<=b[0]<SIZE and 0<=b[1]<SIZE):
            return False
        x,y = int(a[0]),int(a[1])
        u,v = int(b[0]),int(b[1])
        dx,dy = b-a
        sx,sy = (1 if dx>0 else -1),(1 if dy>0 else -1)
        while self.walkable[y,x]:
            if x==u and y==v:
                return True
            tx = (x+(dx>0)-a[0])/dx if x!=u else math.inf
            ty = (y+(dy>0)-a[1])/dy if y!=v else math.inf
            if abs(tx-ty)<1.e-9:
                if not (self.walkable[y,x+sx] and self.walkable[y+sy,x]):
                    return False
                x,y = x+sx,y+sy
            elif tx<ty:
                x += sx
            else:
                y += sy
        return False
