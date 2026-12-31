"""One causal rendering and one visual pass per post-placement frame of 007-J."""
import json
import numpy as np
import torch

if __package__:
    from . import agent_h, body_f, data_h, encode_h, model_j as j, render_j, tracks_h, runtime_h
else:
    import agent_h, body_f, data_h, encode_h, model_j as j, render_j, tracks_h, runtime_h


def networks(arm,device,folder=None,frozen=False):
    front,tail,motion=j.build(device,body=arm in ('D','G'))
    if not frozen:
        folder=folder or j.OUT/'models'/arm
        record=json.loads((folder/'lock.json').read_text())
        path=folder/'best.pt'
        if record['arm']!=arm or record['sha256']!=body_f.digest(path):
            raise ValueError(f'Checkpoint mismatch for {arm}')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        motion.load_state_dict(saved['motion'])
        tail.load_state_dict(saved['tail'])
    return front,tail,motion


def project_estimate(m0,q,chart):
    return agent_h.apply_chart(chart,agent_h.project(q,m0))


def feedback(base,previous,delta,gain):
    """Transport only the last correction. Never keep a running sum of corrections."""
    if not gain or previous is None:
        return base.copy()
    old,xy,valid=previous
    if not valid:
        return base.copy()
    first,last=tracks_h.transform(delta,np.stack([old,xy]))
    return base+gain*np.clip(last-first,-32.,32.)


class Player:
    def __init__(self,arm='C',frozen=False,folder=None,gain=0.,device=None,accelerated=True):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.arm,self.gain=arm,gain
        self.accelerated=accelerated and self.device=='cuda'
        self.front,self.tail,self.motion=networks(arm,self.device,folder,frozen)
        # Reuse the original H3 calibration only at placement, even after fine tuning.
        self.init=encode_h.Encoder(self.device)

    def tensor(self,x):
        return torch.as_tensor(x,device=self.device,dtype=torch.float32)

    @torch.inference_mode()
    def reset(self,rgb,click):
        vec=self.init.encode([rgb])[0]
        self.desc,self.grid=vec[:198],vec[198:].astype('e')
        self.click=np.asarray(click,dtype='f')
        self.bank=tracks_h.Chart(rgb)
        self.capture=None
        self.state=self.previous=None
        self.m0,self.origin=self.motion.h.initialize(self.tensor(self.desc[None]),self.tensor(self.click[None]))
        self.m=self.m0[0].cpu().numpy()
        self.q=self.origin[0].cpu().numpy()
        self.traveled=np.zeros(2,'f')

    def _observe(self,frame,batch,grid,state):
        feature=self.tail(self.front(frame).half().float(),grid,self.arm=='G')
        pred,logit,_,idx,state=self.motion(batch,feature[:,None],state)
        return torch.cat([pred.flatten(),logit.sigmoid().flatten(),idx.float().flatten()]),state

    def _advance(self,frame,inputs,body_grid):
        if self.state is None or not self.accelerated:
            img=torch.as_tensor(frame[None],device=self.device)
            obs=data_h.stack([inputs],self.device)
            grid=self.tensor(body_grid) if body_grid is not None else None
            answer,self.state=self._observe(img,obs,grid,self.state)
        else:
            fields=('motion','chart','bank','cue')
            contents=[frame.ravel(),*(inputs[k].ravel() for k in fields)]
            if body_grid is not None:
                contents.append(body_grid.ravel())
            array=np.concatenate(contents,dtype=np.float32)
            if self.capture is None:
                sizes=[v.size for v in contents]
                shapes=[inputs[k].shape for k in fields]
                image_shape=frame.shape
                has_grid=body_grid is not None
                previous=self.state
                def run(packed):
                    values=packed.split(sizes)
                    batch={k:v.view(1,*shape) for k,v,shape in zip(fields,values[1:],shapes)}
                    return self._observe(values[0].view(1,*image_shape),
                                         batch,values[-1].view(1,9,2) if has_grid else None,previous)
                self.capture=runtime_h.Replay(run)
            answer,state=self.capture(array)
            for i in (2,4):
                self.state[i].copy_(state[i])
            for old,new in zip(self.state[3],state[3]):
                old.copy_(new)
        return answer.cpu().numpy()

    def erase(self):
        self.bank.erase()

    @torch.inference_mode()
    def step(self,rgb,action):
        action=np.asarray(action,dtype='f')
        row=self.bank.step(rgb)
        chart=row['short']
        self.traveled+=action
        q=self.q+self.traveled
        v=q[0]*self.m[:3]+q[1]*self.m[3:]
        first=v[:2]/max(.2,v[2]+np.float32(1.))+data_h.CENTER
        h=chart.astype('f')
        base=((h[:2,:2]@first+h[:2,2])/max(.18,h[2,:2]@first+h[2,2])).clip(-1280,1920)
        foot=feedback(base,self.previous,row['delta'],self.gain if row['info'][0]>=6/32 else 0)
        diameter=float(j.footprint(self.m,chart,q)) if self.arm!='B' else 24.
        frame=rgb if self.arm=='A' else render_j.sphere(rgb,foot,diameter)
        grid=j.roi(foot[None],diameter) if self.arm in ('D','G') else None
        inputs=data_h.assemble(np.stack([self.desc]*2),np.stack([self.grid]*2),
               row['tracks'][None],row['info'][None],chart[None],chart[None],self.click,action[None])
        values=self._advance(body_f.resize(frame),inputs,grid)
        xy=values[:2].copy()
        confidence=float(values[2])
        valid=bool(j.valid(xy,confidence,row['info']))
        self.previous=base,xy,valid
        used=np.zeros(32,bool)
        used[values[3:].astype(int)]=True
        used &= row['tracks'][:,4]>.5
        return dict(xy=xy,confidence=confidence,valid=valid,foot=foot,diameter=diameter,
                    points=row['tracks'][:,2:4],used=used,memory=32,revisits=0)
