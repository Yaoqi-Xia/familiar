"""Name-bound capture, numeric camera check and an archived clean RGB source."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NAME = 'Arducam 8MP USB Camera'


def index_of(name):
    # Enumerate on the same backend as capture. Never substitute another webcam.
    helper = ROOT/'.conda/familiar/python.exe'
    code = ('import json,cv2;from cv2_enumerate_cameras import enumerate_cameras;'
            'print(json.dumps([(c.index,c.name) for c in enumerate_cameras(cv2.CAP_DSHOW)]))')
    devices = json.loads(subprocess.check_output([str(helper if helper.exists() else sys.executable),
                                                 '-B','-s','-c',code],timeout=12))
    matches = [i for i,label in devices if label.casefold()==name.casefold()]
    if len(matches)!=1:
        raise RuntimeError(f'Expected one DirectShow device named {name}. Found {len(matches)}.')
    return matches[0]


class Camera:
    def __init__(self,name=NAME):
        number = index_of(name)
        cap = self.cap = cv2.VideoCapture(number,cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                raise RuntimeError(f'Could not open {name} via DirectShow')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            cap.set(cv2.CAP_PROP_FPS,30)
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            for _ in range(8):
                self.read()
            code = int(cap.get(cv2.CAP_PROP_FOURCC))&0xffffffff
            self.info = dict(device=name,index=number,backend=cap.getBackendName(),
                             fourcc=code.to_bytes(4,'little').decode('ascii','replace'),
                             width=1280,height=720,reported_fps=cap.get(cv2.CAP_PROP_FPS))
        except BaseException:
            cap.release()
            raise

    def read(self):
        ok,frame = self.cap.read()
        t = perf_counter()
        if not ok or frame is None or frame.shape!=(720,1280,3):
            raise RuntimeError('Missing 1280 x 720 camera frame')
        return t,cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


def probe(seconds=10.,name=NAME):
    cv2.setNumThreads(1)
    camera = Camera(name)
    measurements = []
    try:
        print('Capturing numeric metrics only',camera.info,flush=True)
        start = perf_counter()
        while perf_counter()-start<seconds:
            t,frame = camera.read()
            small = cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
            corners = cv2.goodFeaturesToTrack(gray,500,.01,10)
            measurements.append([t,float(gray.mean()),float(gray.std()),
                                 float(cv2.Laplacian(gray,cv2.CV_32F).var()),
                                 len(corners) if corners is not None else 0])
    finally:
        camera.close()
    times,*cols = np.asarray(measurements).T
    if len(times)<2:
        raise RuntimeError('Insufficient camera frames')
    report = dict(camera=camera.info,frames=len(times),seconds=float(times[-1]-times[0]),
        fps=float(1/np.diff(times).mean()),p95_gap_ms=float(np.percentile(np.diff(times),95)*1000),
        **{k:float(np.median(c)) for k,c in zip(('luma','contrast','laplacian_var','corners'),cols)})
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=10.)
    parser.add_argument('--camera',default=NAME)
    opt = parser.parse_args()
    result = probe(opt.seconds,opt.camera)
    folder = ROOT/'runs/007_spatial_memory/live_n'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'probe.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)
