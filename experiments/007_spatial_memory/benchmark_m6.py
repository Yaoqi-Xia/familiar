"""Check streaming D against archived replay, including a long failure and a new 8 L route."""
import json
import cv2
import numpy as np
import torch

if __package__:
    from . import benchmark_m as live, replay_m6 as replay, smooth_m6, wide_m5, vision_g
else:
    import benchmark_m as live, replay_m6 as replay, smooth_m6, wide_m5, vision_g


VAL = (9,13,16,18,21,24,29,40)
CASES = [('val',i) for i in VAL]+[('long',18),('r8',41)]


class Stream(live.Minimal):
    def __init__(self):
        super().__init__('M0')

    def reset(self,rgb,click):
        super().reset(rgb,click)
        self.bank = wide_m5.Wide(self.desk.prev)
        self.filter = smooth_m6.Stabilizer()
        self.log = []

    def step(self,rgb,command_l):
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        first,raw,chart,_ = self.desk.step(gray,command_l)
        chart = chart.astype('f').astype(float)
        wide,ok = self.bank.step(gray,chart)
        xy = self.filter.step(first,raw,chart,wide,ok)
        self.log.append((ok,self.filter.confirmed))
        return xy


@torch.inference_mode()
def run():
    vision_g.prepare()
    player = Stream()
    report = dict(gpu=torch.cuda.get_device_name(),opencv=cv2.__version__,torch=torch.__version__,
                  parameters=player.parameters,warmup=live.WARMUP,precision='FP32',batch=1,
                  measured='In-memory RGB and command to CPU contact. No capture, disk or rendering.',
                  cases=[])
    timings = []
    for j,(split,i) in enumerate([('val',live.WARMUP),*CASES]):
        camera = 'long' if split in replay.ADDED else split
        with np.load(replay.tracks_h.source(camera,i)) as scene:
            rgb,click = scene['rgb'],scene['xy'][0]
            if split in replay.ADDED:
                with np.load(replay.path(replay.OUT/'routes'/split,i)) as routes:
                    commands = routes['commands']
            else:
                commands = scene['actions'].astype(float)/replay.geo.NOMINAL
        duration,xy = live.replay(player,rgb,click,commands)
        del rgb
        if j==0:
            continue
        with np.load(replay.path(replay.OUT/'pred'/split,i)) as z:
            accepted,confirmed = np.array(player.log).T
            err = replay.geo.norm(z['D']-xy)
            result = dict(split=split,i=i,steps=len(err)-1,placement_ms=float(duration[0]),
                          accept_mismatch=int((z['accept']!=accepted).sum()),
                          confirm_mismatch=int((z['confirmed']!=confirmed).sum()),
                          mean_px=float(err.mean()),max_px=float(err.max()),
                          latency=live.latency(duration[1:]))
        report['cases'].append(result)
        timings.append(duration[1:])
        print(split,i,round(result['latency']['fps'],1),result['max_px'],
              result['accept_mismatch'],result['confirm_mismatch'],flush=True)
    report.update(validation=live.latency(np.concatenate(timings[:len(VAL)])),
                  all=live.latency(np.concatenate(timings)))
    (replay.OUT/'benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
