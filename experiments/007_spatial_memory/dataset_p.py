"""GPU-resident compact corpus. Only crop RGB, chart and current pose in the input path."""
import numpy as np
import torch
from runtime.world_p import OUT, sample, lattice


def advance(pos,effect):
    x,y,t = pos.unbind(-1)
    u,v,r = effect[...,:3].unbind(-1)
    return torch.stack([x+t.cos()*u-t.sin()*v,y+t.sin()*u+t.cos()*v,t+r],-1)


class Corpus:
    def __init__(self,split,n,geo=False,device='cuda'):
        self.device = device
        self.grid = lattice(device)
        self.n = n
        fields = {k:[] for k in ('pos','action','outcome','branch_index','branch_action','branch_outcome')}
        atlas,charts,indices = [],[],[]
        offset = 0
        for i in range(n):
            name = f'{i:04d}'
            with np.load(OUT/f'data/{split}/{name}.npz') as d:
                im = np.load(OUT/f'geo/{split}/{name}.npy') if geo else d['rgb']
                atlas.append(im)
                charts.append(d['H'])
                indices.append(d['frame'].astype('int64')+offset)
                offset += len(im)
                for k in fields:
                    fields[k].append(d[k])
        self.images = torch.from_numpy(np.concatenate(atlas)).to(device)
        del atlas
        self.H = torch.from_numpy(np.concatenate(charts)).to(device)
        self.ids = torch.from_numpy(np.stack(indices)).to(device)
        for k,v in fields.items():
            setattr(self,k,torch.from_numpy(np.stack(v)).to(device))
        self.branch_index = self.branch_index.long()

    def crops(self,s,t,pos,body):
        ids = self.ids[s,t].flatten()
        return sample(self.images,ids,self.H[ids],pos.reshape(-1,3),self.grid,body)

    def batch(self,b,k,body,hist=1):
        def pick(n):
            return torch.randint(n,(b,),device=self.device)
        s,j,t = pick(self.n),pick(4),pick(49-k)
        if k==1:
            m,a = pick(8),pick(9)
            alt = pick(4)==0
            j1,t1 = self.branch_index[s,m].unbind(-1)
            j,t = torch.where(alt,j1,j),torch.where(alt,t1,t)
        times = t[:,None]+torch.arange(-hist,k+1,device=self.device)
        idx = s[:,None],j[:,None],times.clamp_min(0)
        poses = self.pos[idx]
        commands = self.action[s[:,None],j[:,None],times[:,hist:-1]]
        outcomes = self.outcome[s[:,None],j[:,None],times[:,hist:-1]]
        if k==1:
            commands = torch.where(alt[:,None,None],self.branch_action[s,m,a][:,None],commands)
            outcomes = torch.where(alt[:,None,None],self.branch_outcome[s,m,a][:,None],outcomes)
            poses[:,-1] = advance(poses[:,hist],outcomes[:,0])
        past = times[:,:hist+1]-1
        prev = self.outcome[s[:,None],j[:,None],past.clamp_min(0)]*(past>=0).unsqueeze(-1)
        crop = self.crops(s[:,None],idx[2],poses,body)
        return crop,poses[:,:,2],prev,commands,outcomes,t
