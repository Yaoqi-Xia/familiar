"""007-O6. Recover a local desk camera from dated planes and tracked image charts.

Coordinates are body lengths on the desk (+x right, +y away, +z up).
The output is a Godot camera with two world units per length. No simulation
labels, player controls or camera pixels enter this module.
"""
from math import atan2, degrees, atan
import numpy as np


CENTER = np.array([319.5,179.5])
WORLD = np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
MAX_AGE = .75
# Keep the moving viewpoint for one short excursion even if the original
# texture cannot be matched. This grant never controls locomotion.
MAX_REFERENCE_AGE = 11.  # Five seconds of normal tracking plus six for display only.
TRIAL = ((6,'still','保持镜头不动，记住当前角度'),
         (16,'near','缓慢靠近狐狸，保持同一角度，停住两秒'),
         (25,'far','慢慢退回初始位置，停住两秒'),
         (35,'high','抬高镜头向下拍，看狐狸头顶'),
         (44,'low','降低镜头斜着拍，保留桌面纹理'),
         (54,'side','移到狐狸侧前方，镜头始终对着狐狸'),
         (60,'return','回到初始角度，保持稳定'))


def prompt(elapsed):
    for deadline,name,message in TRIAL:
        if elapsed<deadline:
            return name,f'{message}   ·   {int(np.ceil(deadline-elapsed))} 秒'
    return 'end','测试完成'


def summarize(rows):
    """Observed camera estimates only. No distance or attitude labels on live input."""
    active = [r for r in rows if r['placed'] and r['epoch']==rows[-1]['epoch']]
    accepted = [r for r in active if 'zoom' in r['perspective']]
    result = dict(frames=len(active),estimates=len(accepted),
                  tracking_only=sum(r['perspective']['tracking_only'] for r in accepted),
                  bridged=sum(r['perspective'].get('bridged',False) for r in accepted),
                  acked_3d=sum('pose3d' in r and r['visible'] and r['rx'] is not None
                               and r['spatial']['view'] in ('rgb','walk') for r in active),
                  phases={})
    for phase in dict.fromkeys(r['phase'] for r in active):
        part = [r for r in active if r['phase']==phase]
        tail = [r for r in part if 'zoom' in r['perspective'] and r['t']>=part[-1]['t']-2.]
        block = dict(frames=len(part),final_two_seconds_estimates=len(tail))
        if tail:
            block.update({k:float(np.median([r['perspective'][k] for r in tail]))
                          for k in ('pitch','orbit','zoom','pixels_per_l')})
            block['legacy_size'] = float(np.median([r['size'] for r in tail]))
        result['phases'][phase] = block
    return result


def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm<1.e-8:
        raise ValueError('degenerate direction')
    return x/norm


def rotation(basis):
    """Nearest orthonormal pair to the first two calibrated homography columns."""
    u,s,vt = np.linalg.svd(basis[:,:2],full_matrices=False)
    if s[1]<1.e-7 or s[0]>3.*s[1]:
        raise ValueError('unreliable desk axes')
    x,y = (u@vt).T
    return np.column_stack((x,y,np.cross(x,y)))


def angles(cv):
    # The optical axis points along the third row of this world-to-CV matrix.
    return (float(np.degrees(np.arcsin(np.clip(-cv[2,2],-1.,1.)))),
            degrees(atan2(cv[0,1],cv[0,0])))


def camera(cv,ray,depth,f,xy,yaw):
    """Pin the projected foot to the tracked pixel while retaining one rigid pose."""
    basis = WORLD@cv.T * np.array([1.,-1.,-1.])
    foot = 2.*WORLD@np.r_[xy,0.]
    eye = foot-2.*WORLD@cv.T@(ray*depth)
    return dict(right=basis[:,0].tolist(),up=basis[:,1].tolist(),back=basis[:,2].tolist(),
                eye=eye.tolist(),foot=foot.tolist(),yaw=float(yaw),fov=degrees(2.*atan(180./f)))


class DeskCamera:
    """Lock the lens on first support, propagate orientation with the fast tracker."""

    def __init__(self):
        self.lens = None
        self.axes = None
        self.stamp = -np.inf
        self.yaw = 0.
        self.reference = None
        self.reacquire = False

    def observe(self,t,h,K,normal):
        """Use the projection saved at geometry capture, even after a camera move."""
        if not np.isfinite(t) or t<=self.stamp:
            return False
        try:
            h,K = np.asarray(h,float),np.asarray(K,float)
            if (not np.isfinite(h).all() or not np.isfinite(K).all() or h[2,2]<=0
                    or np.linalg.det(h)>=-1.e-9):
                return False
            # Fixed-focus centered pinhole, one focal length in 640 x 360 pixels.
            f = float(np.mean([K[0,0],K[1,1]])) if self.lens is None else self.lens[0,0]
            if not 90.<f<2500.:
                return False
            lens = np.array([[f,0.,CENTER[0]],[0.,f,CENTER[1]],[0.,0.,1.]])
            inv = np.linalg.solve(lens,h)
            ray = inv[:,2]/inv[2,2]
            n = unit(np.asarray(normal,float))
            if -n@ray<.12:
                return False
            if self.axes is None:
                # The first view defines right on the table. It fixes the yaw gauge.
                x = unit(np.cross(n,[0.,1.,0.]))
            else:
                prior = rotation(inv@self.axes)
                if prior[:,2]@n<.50:
                    return False
                # Correct the tracked normal gradually. Keep the existing in-plane heading.
                gain = np.clip(1.-np.exp(-(t-self.stamp)/.85),.06,.42)
                n = unit((1.-gain)*prior[:,2]+gain*n)
                x = unit(prior[:,0]-n*(n@prior[:,0]))
            axes = np.linalg.solve(inv,np.column_stack((x,np.cross(n,x))))
            if not np.isfinite(axes).all():
                return False
            self.axes,self.lens,self.stamp = axes,lens,t
            self.reacquire = False
            return True
        except (ValueError,np.linalg.LinAlgError):
            return False

    def project(self,t,h,xy,pixel,size,grade,delta=(0.,0.),*,inliers=0,age=0.,home=None):
        """Use screen area and incidence to recover z, avoiding metric depth drift."""
        dx,dy = delta
        if np.hypot(dx,dy)>1.e-6:
            self.yaw = atan2(dx,-dy)
        bridge = (grade=='poor' and inliers>=16 and 5.<age<=MAX_REFERENCE_AGE
                  and t-self.stamp<=MAX_REFERENCE_AGE and home is not None
                  and 36.<=home[0]<=603. and 36.<=home[1]<=323.)
        if grade not in ('good','fair') and not bridge:
            self.reacquire = True
        if (self.axes is None or self.reacquire or t<self.stamp
                or not 3.<size<180. or not np.isfinite([*pixel,*xy,self.yaw]).all()):
            return None
        try:
            h = np.asarray(h,float)
            if not np.isfinite(h).all() or np.linalg.det(h)>=-1.e-9:
                return None
            cv = rotation(np.linalg.solve(self.lens,h@self.axes))
            f = self.lens[0,0]
            ray = np.r_[(np.asarray(pixel)-CENTER)/f,1.]
            incidence = -cv[:,2]@ray
            if not .12<incidence<2.:
                return None
            # For a unit area on the support, pixel area = (f/z)^2 * incidence.
            depth = float(f*np.sqrt(incidence)/size)
            if not 1.35<depth<500.:
                return None
            pitch,orbit = angles(cv)
            if self.reference is None:
                self.reference = depth
            return (camera(cv,ray,depth,f,xy,self.yaw),
                    dict(pitch=pitch,orbit=orbit,depth_l=depth,zoom=self.reference/depth,
                         pixels_per_l=float(f/depth),age_s=t-self.stamp,
                         tracking_only=bool(t-self.stamp>MAX_AGE),bridged=bool(bridge)))
        except (ValueError,np.linalg.LinAlgError):
            return None
