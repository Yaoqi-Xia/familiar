"""Frozen MoGe-2 Small and display-only views of one dated observation."""
from dataclasses import dataclass
from importlib import import_module
import os
import subprocess
from pathlib import Path
from time import perf_counter
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Observation:
    depth: np.ndarray
    K: np.ndarray
    normal: np.ndarray
    ms: float

    def points(self):
        """Camera-space XYZ, in metres. Invalid pixels stay invalid."""
        y,x = np.indices(self.depth.shape,dtype=np.float32)
        return np.dstack(((x-self.K[0,2])/self.K[0,0],
                          (y-self.K[1,2])/self.K[1,1],np.ones_like(x)))*self.depth[...,None]


class Frozen:
    def __init__(self):
        self.base = import_module('experiments.007_spatial_memory.moge_l')
        self.model,self.torch = self.base.model_and_torch()

    def infer(self,rgb):
        torch = self.torch
        start = perf_counter()
        with torch.inference_mode():
            image = torch.from_numpy(rgb).cuda().permute(2,0,1).float().div_(255)
            out = self.model.infer(image,num_tokens=1200,use_fp16=True)
            K = self.base.intrinsics(out['intrinsics'].cpu().numpy(),rgb.shape)
            depth = out['depth'].cpu().numpy().copy()
            depth[~np.isfinite(depth)|(depth<=0)] = np.nan
            normal = out['normal'].cpu().numpy()
        return Observation(depth,K,normal,1000*(perf_counter()-start))

    def peak_mib(self):
        return self.torch.cuda.max_memory_allocated()/2**20


class Geometry:
    """Keep the original H3 and MoGe interpreters isolated via private binary pipes."""
    def __init__(self):
        base = ROOT/'.conda/familiar'
        env = dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1')
        env['PATH'] = f"{base};{base}/Library/bin;{base}/Scripts;"+env['PATH']
        self.proc = subprocess.Popen([str(base/'python.exe'),'-B','-s','-m','runtime.geometry'],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.peak = 0.
        if self.proc.stdout.readline()!=b'READY\n':
            self.close()
            raise RuntimeError('MoGe worker failed to initialize. See its traceback.')

    def infer(self,rgb):
        if rgb.shape!=(360,640,3) or rgb.dtype!=np.uint8:
            raise ValueError('Expected 640 x 360 clean RGB')
        self.proc.stdin.write(rgb.tobytes())
        self.proc.stdin.flush()
        buf = self.proc.stdout.read(8*11+4*360*640*4)
        if len(buf)!=8*11+4*360*640*4:
            raise RuntimeError('Truncated MoGe result')
        info = np.frombuffer(buf,'<f8',11)
        self.peak = info[10]
        data = np.frombuffer(buf,'<f4',offset=88)
        return Observation(data[:230400].reshape(360,640),info[:9].reshape(3,3),
                           data[230400:].reshape(360,640,3),float(info[9]))

    def close(self):
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(5)
        self.proc.stdout.close()


def walk_view(rgb,grid,walkable,center,H,ready):
    """Project desk-aligned cells onto the current image, never onto sensor input."""
    small = cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
    palette = np.full((96,96,3),[67,77,92],np.uint8)
    palette[grid[:,:,5]>0] = [243,168,51]
    palette[(grid[:,:,3]>0)|(grid[:,:,0]<-.1)] = [233,63,70]
    if ready:
        palette[walkable] = [32,205,143]
    matrix = H@np.array([[.25,0.,center[0]-12],[0.,.25,center[1]-12],[0.,0.,1.]])
    layer = cv2.warpPerspective(palette,matrix,(640,360),flags=cv2.INTER_NEAREST,
                                borderValue=(67,77,92))
    return cv2.addWeighted(small,.55,layer,.45,0)


def occluders(obs,heights,plane,unit,old_H,H,pos,size):
    """Experimental foreground strips over a vertical billboard, not a mesh depth test."""
    def point(mat):
        p = mat@np.r_[pos,1.]
        return p[:2]/max(.1,p[2])
    u,v = point(old_H)
    if np.linalg.norm(point(H)-[u,v])>3.:
        return []
    ray = np.linalg.solve(obs.K,[u,v,1.])
    cosine = -plane[:3]@ray
    if cosine<.12 or not unit>0:
        return []
    z = plane[3]/cosine
    x0,y0 = max(0,int(u-size)),max(0,int(v-1.4*size))
    x1,y1 = min(640,int(u+size)),min(360,int(v+.6*size))
    if x1<=x0 or y1<=y0:
        return []
    depth = obs.depth[y0:y1,x0:x1]
    raised = heights[y0:y1,x0:x1]>.15
    # Account for the relative camera depth of the top of the standing pet.
    surface = z+unit*plane[2]*np.clip((v-np.arange(y0,y1))/size,0.,1.2)
    front = (depth<surface[:,None]-.12*unit)&raised
    result = []
    for i,line in enumerate(front):
        edges = np.flatnonzero(np.diff(np.r_[False,line,False])).reshape(-1,2)
        for left,right in edges:
            if right-left>=2:
                result.append([int(x0+left),y0+i,int(x0+right),y0+i+1])
        if len(result)>600:
            return []
    return result


def view(kind,rgb,obs,heights):
    """Display a source-frame diagnostic. Never feed the visualization back."""
    mask = np.isfinite(obs.depth)
    if kind=='normal':
        color = np.clip(127.5*(np.nan_to_num(obs.normal)+1.),0,255).astype('uint8')
    elif kind=='cloud':
        xyz = obs.points()[::2,::2]
        pixels = rgb[::2,::2]
        use = np.isfinite(xyz).all(-1)
        color = np.full_like(rgb,(12,21,32))
        if use.sum()>20:
            pts = xyz[use]
            q = pts-np.median(pts,axis=0)
            uv = q@np.array([[.89,.19],[0.,.91],[.45,-.36]])
            scale = np.percentile(abs(uv),96,axis=0)
            x,y = np.rint(uv*min([300.,162.]/np.maximum(.001,scale))+[320,180]).astype(int).T
            good = (x>=0)&(x<640)&(y>=0)&(y<360)
            color[y[good],x[good]] = pixels[use][good]
        return color
    else:
        if kind=='depth':
            a = obs.depth
            lo,hi = np.percentile(a[mask],[3,97]) if mask.any() else (0.,1.)
            values = 1.-(a-lo)/max(.001,hi-lo)
        else:
            values = (heights+.4)/1.6
            mask = np.isfinite(heights)
        v = np.clip(np.nan_to_num(values)*255,0,255).astype('uint8')
        color = cv2.applyColorMap(v,cv2.COLORMAP_TURBO)[:,:,::-1].copy()
    color[~mask] = [18,24,32]
    return color


if __name__=='__main__':
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    net = Frozen()
    output.write(b'READY\n')
    output.flush()
    while raw:=sys.stdin.buffer.read(360*640*3):
        img = np.frombuffer(raw,np.uint8).reshape(360,640,3).copy()
        result = net.infer(img)
        output.write(np.r_[result.K.ravel(),result.ms,net.peak_mib()].astype('<f8').tobytes())
        output.write(result.depth.tobytes())
        output.write(result.normal.tobytes())
        output.flush()
