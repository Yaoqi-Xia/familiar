"""Replay each M5 deployment path from live, batch-one RGB and executed commands."""
import gc
import json

import cv2
import numpy as np
import torch

if __package__:
    from . import benchmark_m as prior, body_f, refs_m5, scale_i as geo, tracks_h, view_m5 as model, vision_g
else:
    import benchmark_m as prior, body_f, refs_m5, scale_i as geo, tracks_h, view_m5 as model, vision_g


class Stream:
    def __init__(self,arm):
        if arm not in ('A','B','C','D','F','G'):
            raise ValueError('No offline controls in the stream')
        minimal = prior.Minimal('M0')
        self.initialize = minimal.initialize
        self.parameters = minimal.parameters
        self.arm = arm

    def native(self,rgb):
        return self.initialize(body_f.resize(rgb)[None])[0].cpu().numpy().astype(float)

    def reset(self,rgb,click):
        native = self.native(rgb)
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        self.desk = prior.Desk(gray,native,click)
        self.scale = geo.DISPLAY/geo.center_scale(native)
        self.click = np.asarray(click,float).copy()
        self.travel = np.zeros(2)
        self.accept = []
        if self.arm=='D':
            self.ref = refs_m5.Single(gray,click)
        if self.arm in ('F','G'):
            self.ref = refs_m5.Multi(gray)

    def step(self,rgb,command):
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        first,raw,chart,support = self.desk.step(gray,command)
        if self.arm=='A':
            return raw
        # The existing M0 bridge exports a float32 chart. Keep the internal
        # tracker in double precision and quantize only this frame's LK hint.
        chart = chart.astype(np.float32).astype(float)
        if self.arm=='G':
            fitted,ok = self.ref.step(gray,chart)
            self.accept.append(ok)
            return model.transform(fitted,first) if ok else raw
        m = self.native(rgb)*self.scale
        self.travel += command
        origin = model.transform(chart,self.click)
        b,_ = model.project_at(m,origin,self.travel,raw)
        if self.arm=='B':
            return b
        if self.arm=='C':
            return model.blend(raw,b,support)[0]
        value,ok = self.ref.step(gray,chart)
        if not ok:
            self.accept.append(False)
            return b
        position = value if self.arm=='D' else model.transform(value,self.click)
        p,valid = model.project_at(m,position,self.travel,b)
        self.accept.append(bool(valid))
        return p


@torch.inference_mode()
def measure(arm):
    gc.collect()
    torch.cuda.empty_cache()
    player = Stream(arm)
    times,errors = [],[]
    decisions = accepted = 0
    for i in (prior.WARMUP,*prior.CLIPS):
        with np.load(tracks_h.source('val',i)) as z:
            rgb,click = z['rgb'],z['xy'][0].copy()
            commands = z['actions'].astype(float)/geo.NOMINAL
        duration,path = prior.replay(player,rgb,click,commands)
        del rgb
        if i==prior.WARMUP:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            continue
        with np.load(tracks_h.path(model.OUT/'pred'/'val',i)) as pred:
            errors.append(geo.norm(path[1:]-pred[arm][1:]))
            if arm in ('D','F','G'):
                decisions += int(np.count_nonzero(pred[arm+'_accept']!=player.accept))
                accepted += sum(player.accept)
        times.append(duration)
    errors = np.concatenate(errors)
    ms = np.stack(times)
    return dict(steps=prior.latency(ms[:,1:]),placement=prior.latency(ms[:,0]),
                full=prior.latency(ms),accepted=accepted,decision_changes=decisions,
                mean_delta=float(errors.mean()),max_delta=float(errors.max()),
                above_005=int((errors>.05).sum()),parameters=player.parameters,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def main():
    vision_g.prepare()
    report = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,opencv=cv2.__version__,
                  precision='FP32',batch=1,warmup=prior.WARMUP,clips=prior.CLIPS,split='val',
                  scope='In-memory RGB to CPU position, excluding capture, files and rendering')
    for arm in 'ABCDFG':
        row = report[arm] = measure(arm)
        print(arm,row['steps']['fps'],row['steps']['p95_ms'],row['decision_changes'],
              row['max_delta'],flush=True)
    (model.OUT/'benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
