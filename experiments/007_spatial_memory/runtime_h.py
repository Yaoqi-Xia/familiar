"""Causal 007-H implementation shared by the viewer and offline verification."""
import json
from pathlib import Path
import numpy as np
import torch

if __package__:
    from . import agent_h, body_f, data_h, encode_h, tracks_h, vision_g
else:
    import agent_h, body_f, data_h, encode_h, tracks_h, vision_g


def restore(out,arm,device,seed=None,pilot=False):
    out=Path(out)
    folder=out/('pilot' if pilot else f'seed_{seed}')
    if seed is None and not pilot:
        spec=json.loads((out/'locked.json').read_text())
        folder=out/f"seed_{spec['seed']}"
    else:
        spec=json.loads((folder/'selection.json').read_text())
    path=folder/(arm+'.pt')
    if spec['sources']!=vision_g.sources() or body_f.digest(path)!=spec['best'][arm]['sha256']:
        raise ValueError('Checkpoint or source mismatch: '+str(path))
    f2=body_f.restore(body_f.source('cpu'),body_f.OUT,'F2')
    net=agent_h.Agent(f2)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval().requires_grad_(False)


def local_step(xy,delta,m,action):
    """H1 uses adjacent frame flow, local F1 differential and no long-term correction."""
    p=tracks_h.transform(delta,np.asarray(xy,dtype=float)[None])[0]
    off=p-data_h.CENTER
    a,b,c,d,e,f=m
    ux,uy,vx,vy=a-c*off[0],b-c*off[1],d-f*off[0],e-f*off[1]
    det=min(-.75,ux*vy-uy*vx)
    qx=(off[0]*vy-off[1]*vx)/det
    qy=(off[1]*ux-off[0]*uy)/det
    scale=1.+c*qx+f*qy
    h=max(.2,scale+c*action[0]+f*action[1])
    shift=np.array([ux*action[0]+vx*action[1],uy*action[0]+vy*action[1]])/h
    return np.clip(p+shift,-1280,1920).astype('f')


def local_path(data):
    xy=[data['start']]
    for d,m,a in zip(data['delta'],data['visual'][1:,:6],data['motion'],strict=True):
        xy.append(local_step(xy[-1],d,m,a))
    return np.stack(xy)


class Replay:
    """Replay the same GPU kernels on new inputs. All buffers belong to this instance."""
    def __init__(self,fn):
        self.fn=fn
        self.graph=None

    def __call__(self,array):
        src=torch.from_numpy(array)
        if self.graph is None:
            self.buffer=src.cuda()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.fn(self.buffer)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output=self.fn(self.buffer)
        else:
            self.buffer.copy_(src)
        self.graph.replay()
        return self.output


class Player:
    """Only raw RGB and executed commands after a one-time placement."""
    def __init__(self,out,arm='H4',pilot=False,accelerated=True):
        self.arm=arm
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.encoder=encode_h.Encoder(self.device)
        self.net=None if arm=='H1' else restore(out,arm,self.device,pilot=pilot)
        self.accelerated=accelerated and self.device=='cuda'
        self.frames=Replay(self.encoder.tensor_features) if self.accelerated else None

    def features(self,rgb):
        if self.frames is None:
            vec=self.encoder.encode([rgb])[0]
        else:
            vec=self.frames(body_f.resize(rgb)[None]).cpu().numpy()[0]
        return vec[:198],vec[198:].astype('e')

    @torch.inference_mode()
    def reset(self,rgb,click):
        self.bank=tracks_h.Chart(rgb)
        self.desc,self.grid=self.features(rgb)
        self.xy=np.array(click,dtype='f')
        self.views={}
        self.read=0
        self.state=None
        self.step_graph=None
        self.erase_time=-1
        self.ready=True

    def erase(self):
        self.bank.erase()
        self.views.clear()
        self.erase_time=self.read=self.bank.t

    def advance(self,inputs):
        if not self.accelerated or self.state is None:
            batch=data_h.stack([inputs],self.device,(*data_h.INPUTS,'key'))
            xy,score,_,selected,self.state,_=self.net(batch,self.arm,state=self.state)
            return torch.cat([xy,score.sigmoid()[...,None],selected.float()],-1).cpu().numpy()[0,0]
        # The first step consumed the click. The remaining steps have fixed size.
        fields=('visual','motion','chart','cue','bank','key')
        packed=np.concatenate([inputs[k].reshape(-1) for k in fields]).astype('f',copy=False)
        if self.step_graph is None:
            shapes=[inputs[k].shape for k in fields]
            sizes=[inputs[k].size for k in fields]
            state=self.state
            model,arm=self.net,self.arm
            def forward(x):
                batch={k:v.view(1,*shape) for k,v,shape in zip(fields,x.split(sizes),shapes)}
                xy,score,_,selected,carry,_=model(batch,arm,state=state)
                return torch.cat([xy,score.sigmoid()[...,None],selected.float()],-1),carry
            self.step_graph=Replay(forward)
        readout,updated=self.step_graph(packed)
        self.state[2].copy_(updated[2])
        if self.state[3] is not None:
            for before,after in zip(self.state[3],updated[3]):
                before.copy_(after)
        return readout.cpu().numpy()[0,0]

    @torch.inference_mode()
    def step(self,rgb,action):
        desc,grid=self.features(rgb)
        row=self.bank.step(rgb)
        t=self.bank.t
        good=row['tracks'][:,4]>.5
        if self.arm=='H1':
            self.xy=local_step(self.xy,row['delta'],desc[:6],action)
            conf=float(good.mean())
            used=good
        else:
            inputs=data_h.assemble(np.stack([self.desc,desc]),np.stack([self.grid,grid]),
                      row['tracks'][None],row['info'][None],row['short'][None],row['long'][None],
                      self.xy,np.asarray(action,dtype='f')[None])
            if row['info'][2]>0:
                self.read=t-int(row['info'][2])
            banks={x[0] for x in self.bank.refs}
            if t-1 in banks or t-1==self.read:
                self.views[t-1]=inputs['bank']
            self.views={k:v for k,v in self.views.items() if k in banks or k==self.read}
            inputs['key']=self.views[self.read]
            result=self.advance(inputs)
            self.xy=result[:2].copy()
            conf=float(result[2])
            used=np.zeros(32,bool)
            used[result[3:].astype(int)]=True
            used &= good
        self.desc,self.grid=desc,grid
        visible=bool((self.xy>=0).all() and (self.xy<=[639,359]).all())
        stable=bool(good.sum()>=6 and conf>=.05)
        return dict(xy=self.xy.copy(),confidence=conf,valid=visible and stable,
                    points=row['tracks'][:,2:4],used=used,
                    memory=32+(32 if self.arm in ('H4','H5i','H5n') and self.read<t else 0),
                    revisits=self.bank.revisits)
