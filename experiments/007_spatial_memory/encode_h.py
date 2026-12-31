"""Frozen simulator-only C and F1 readout. Never query the birth or contact."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch

if __package__:
    from . import body_f, tracks_h, vision_g
else:
    import body_f, tracks_h, vision_g


class Encoder:
    def __init__(self, device):
        vision_g.prepare()
        self.device = device
        self.net = body_f.source(device)
        self.readout = body_f.restore(self.net, body_f.OUT, 'F1').to(device)
        self.readout.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, frames):
        x = torch.as_tensor(np.stack([body_f.resize(f) for f in frames]),device=self.device)
        return self.tensor_features(x).cpu().numpy()

    def tensor_features(self,x):
        center = self.readout.center.expand(len(x),2)
        tokens, ref = body_f.encode(self.net, x, center)
        c, _ = vision_g.body_context(self.readout,tokens,ref,center)
        m = vision_g.coefficients(self.readout,c,center-center)
        # Reuse learned F1 compression at each of the 32 grid locations.
        grid = self.readout.compress(tokens.view(-1,14,14,192)[:,4:11:2,::2])
        grid = torch.nn.functional.interpolate(grid.permute(0,3,1,2),size=(4,8),mode='bilinear')
        return torch.cat([m,c,grid.permute(0,2,3,1).flatten(1)],1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=tracks_h.OUT)
    p.add_argument('--splits',nargs='+',default=list(tracks_h.COUNTS))
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=2**31)
    p.add_argument('--reverse',action='store_true')
    a = p.parse_args()
    encoder = Encoder('cuda')
    start = time.time()
    for split in a.splits:
        order=range(a.start,min(a.stop,tracks_h.COUNTS[split]))
        for i in reversed(order) if a.reverse else order:
            target = tracks_h.path(a.out/'visual'/split,i)
            if target.exists():
                if a.reverse:
                    break
                continue
            src = tracks_h.source(split,i)
            while not src.exists():
                time.sleep(2)
            if target.exists():
                continue
            with np.load(src) as scene:
                frames = scene['rgb']
            results = np.concatenate([encoder.encode(frames[j:j+96]) for j in range(0,len(frames),96)])
            if not target.exists():
                tracks_h.save(target,desc=results[:,:198],grid=results[:,198:].astype('e'))
            del frames
            if i%32==0 or i+1==tracks_h.COUNTS[split]:
                print(split,i+1,round(time.time()-start,1),results.shape,flush=True)


if __name__=='__main__':
    main()
