"""Indexed GPU arrays for 007-Q. Neither scene truth nor frozen P geometry enters training."""
import numpy as np
import torch
from runtime.world_q import OUT, advance


SIZES = dict(train=1024,val=128,test=256)
PILOT = dict(train=128,val=32,test=64)


class Data:
    def __init__(self,split='train',pilot=False,device='cuda'):
        self.n = (PILOT if pilot else SIZES)[split]
        self.device = device
        fields = {k:[] for k in ('pos','action','outcome','branch_action','branch_outcome','branch_index')}
        atlas,hh,ids = [],[],[]
        offset = 0
        for i in range(self.n):
            with np.load(OUT.parent/f'world_p/data/{split}/{i:04d}.npz') as d:
                x = np.load(OUT/f'features/{split}/{i:04d}.npy')
                assert x.shape==(len(d['H']),128,128,10)
                atlas.append(x)
                hh.append(d['H'])
                ids.append(d['frame'].astype('int64')+offset)
                offset += len(x)
                for k in fields:
                    fields[k].append(d[k])
        self.x = torch.from_numpy(np.concatenate(atlas)).to(device)
        del atlas
        self.h = torch.from_numpy(np.concatenate(hh)).to(device)
        self.id = torch.from_numpy(np.stack(ids)).to(device)
        # Each recorded trajectory maps to one scene. Augmentations affect
        # training only. P's four per-scene indices stay stable for evaluation.
        index = np.arange(self.n).repeat(4)
        for key in ('pos','action','outcome'):
            fields[key] = np.concatenate(fields[key])
        if split=='train' and not pilot:
            with np.load(OUT/'extra.npz') as d:
                index = np.concatenate([index,d['scene']])
                for key in ('pos','action','outcome'):
                    fields[key] = np.concatenate([fields[key],d[key]])
        for key,value in fields.items():
            setattr(self,key,torch.from_numpy(np.asarray(value)).to(device))
        self.scene = torch.from_numpy(index).long().to(device)
        self.branch_index = self.branch_index.long()
        hit = self.outcome[:,:,3:].amax(-1)>.5
        fresh = hit & ~torch.nn.functional.pad(hit[:,:-1],(1,0))
        self.onsets = fresh.nonzero()
        self.base = self.n*4

    def window(self,b,k,train):
        device = self.device
        def pick(n,size=b):
            return torch.randint(n,(size,),device=device)
        row = pick(self.base)
        t = pick(49-k)
        if train:
            extra = len(self.scene)-self.base
            if extra:
                row = torch.where(pick(4)==0,self.base+pick(extra),row)
            # Present the first step of a new contact at various forecast horizons.
            ri,ti = self.onsets[pick(len(self.onsets))].unbind(-1)
            use = pick(4)==0
            row,t = torch.where(use,ri,row),torch.where(use,(ti-pick(k)).clamp(0,48-k),t)
        if k==1:
            # Half of the minibatch is paired. Two different requests at an
            # identical state share the same warm-up and observation.
            count = b//4
            scene = pick(self.n,count)
            m = pick(8,count)
            j,tt = self.branch_index[scene,m].unbind(-1)
            a = pick(9,count)
            a = torch.cat([a,(a+1+pick(8,count))%9])
            row = torch.cat([(4*scene+j).repeat(2),row[2*count:]])
            t = torch.cat([tt.repeat(2),t[2*count:]])
        times = t[:,None]+torch.arange(-1,k+1,device=device)
        s = self.scene[row]
        ids = self.id[s[:,None],times.clamp_min(0)]
        pos = self.pos[row[:,None],times.clamp_min(0)]
        cmd = self.action[row[:,None],times[:,1:-1]]
        outcome = self.outcome[row[:,None],times[:,1:-1]]
        if k==1:
            ix = scene.repeat(2),m.repeat(2),a
            cmd[:2*count,0] = self.branch_action[ix]
            outcome[:2*count,0] = self.branch_outcome[ix]
            pos[:2*count,2] = advance(pos[:2*count,1],outcome[:2*count,0])
        past = times[:,:2]-1
        prev = self.outcome[row[:,None],past.clamp_min(0)]*(past>=0).unsqueeze(-1)
        return ids,pos,cmd,outcome,prev,t
