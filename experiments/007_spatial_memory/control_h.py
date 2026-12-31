"""H0: frozen G2, G3 and five-reference control on unseen RGB sequences."""
import argparse
import time
import zipfile
from pathlib import Path
import numpy as np
import torch

if __package__:
    from . import joint_g, landmarks_g, vision_g, tracks_h as paths
else:
    import joint_g, landmarks_g, vision_g, tracks_h as paths


def rgb_array(path):
    """Stream long RGB clips without allocating a second 1.25 GB buffer."""
    with zipfile.ZipFile(path) as z:
        member=z.getinfo('rgb.npy')
        if member.compress_type!=zipfile.ZIP_STORED:
            with np.load(path) as f:
                return f['rgb']
        with path.open('rb') as f:
            f.seek(member.header_offset+26)
            sizes=np.frombuffer(f.read(4),dtype='<u2')
            f.seek(int(sizes.sum()),1)
            if np.lib.format.read_magic(f)!=(1,0):
                raise ValueError(path)
            shape,order,kind=np.lib.format.read_array_header_1_0(f)
            if order or kind!=np.uint8 or shape[1:]!=(360,640,3):
                raise ValueError(path)
            return np.memmap(path,mode='r',dtype=kind,offset=f.tell(),shape=shape)


class Control:
    def __init__(self):
        vision_g.prepare()
        self.vision = vision_g.Vision('cuda')
        self.arms = {arm:joint_g.restore(arm,self.vision.bodies['F2'],vision_g.OUT,'cuda')
                     for arm in ('G2','G3')}

    @torch.inference_mode()
    def infer(self, rgb, clicks, actions):
        v = self.vision
        features = v.clips(rgb, clicks, True)
        commands = v.tensor(actions).float()
        slots = v.tensor(features['slots'])
        results = {}
        for name, model in self.arms.items():
            scene = v.tensor(features['F2' if name=='G3' else 'F1'])
            xy = model(scene,slots,commands)[0]
            results[name] = np.concatenate([clicks[:,None],xy.cpu().numpy()],1)
        fixed = model(scene[:,:1].expand_as(scene),slots,commands)[0]
        offset = np.concatenate([clicks[:,None],fixed.cpu().numpy()],1)-clicks[:,None]
        results['Multi'] = landmarks_g.warp(features['points'],features['gates'],offset,results['G3'])[0]
        return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=paths.OUT)
    p.add_argument('--splits',nargs='+',default=['test','unseen','long'])
    a=p.parse_args()
    net=Control()
    start=time.time()
    for split in a.splits:
        batch=1 if split=='long' else 4
        for i in range(0,paths.COUNTS[split],batch):
            targets=[paths.path(a.out/'h0'/split,j) for j in range(i,i+batch)]
            if all(t.exists() for t in targets):
                continue
            rgbs, clicks, actions = [],[],[]
            for j in range(i,i+batch):
                file=paths.source(split,j)
                while not file.exists():
                    time.sleep(2)
                with np.load(file) as f:
                    rgbs.append(rgb_array(file))
                    clicks.append(f['xy'][0])
                    actions.append(f['actions'])
            results=net.infer(rgbs[0][None] if batch==1 else np.stack(rgbs),np.stack(clicks),np.stack(actions))
            del rgbs
            for k,t in enumerate(targets):
                paths.save(t,**{arm:q[k] for arm,q in results.items()})
            if i%8==0:
                print(split,i,round(time.time()-start,1),flush=True)


if __name__=='__main__':
    main()
