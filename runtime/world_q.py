"""007-Q. First-person RGB + geometry and action-conditioned local feature prediction."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .world_p import D, World


OUT = Path(__file__).resolve().parents[1]/'runs/007_spatial_memory/world_q'
DEFAULT = OUT/'models/C_72001.pt'


def advance(pose,effect):
    x,y,t = pose.unbind(-1)
    a,b,r = effect[...,:3].unbind(-1)
    return torch.stack((x+t.cos()*a-t.sin()*b,y+t.sin()*a+t.cos()*b,t+r),-1)


def image_input(packed,pose,rgb_only=False):
    """The frame is never rotated. Only the origin of the coordinate channels changes."""
    rgb = packed[...,:3].float()
    if rgb_only:
        return rgb.permute(0,3,1,2)
    origin = F.pad(pose[:,:2].float(),(0,1))[:,None,None]
    valid = packed[...,9:].float()
    xyz = (packed[...,3:6].float()-origin).clamp(-8.,8.)/8.
    x = torch.cat([rgb,xyz*valid,packed[...,6:9].float()*valid,valid],-1)
    return x.permute(0,3,1,2)


class WorldQ(World):
    """All arms share the same feature readout and two 66-token attention blocks."""
    def __init__(self,arm='C'):
        if arm not in ('A','B','C','D','E'):
            raise ValueError(arm)
        super().__init__(memory=arm!='D')
        self.arm = arm
        self.local = arm in ('A','C','D')
        self.encoder[0] = nn.Conv2d(3 if arm=='A' else 10,32,4,2,1,bias=False)
        # Two spatial readouts from the first feature map, no second encoder.
        self.focus = nn.Sequential(nn.Linear(2*9*32,D),nn.LayerNorm(D))
        self.merge = nn.Linear(64,D,bias=False)
        if arm!='B':
            del self.change
        if self.local:
            self.kernel = nn.Linear(2*D,18)
            with torch.no_grad():
                self.kernel.bias.view(2,9)[:,4].add_(2.)
        offsets = [[x*.32,y*.32] for y in (-1,0,1) for x in (-1,0,1)]
        self.register_buffer('offsets',torch.tensor(offsets))

    def observe(self,packed,pose):
        x = image_input(packed,pose,self.arm=='A')
        field = self.encoder[:3](x)
        e = self.norm(self.encoder[3:](field).flatten(2).transpose(1,2))
        return field,e

    def neighborhood(self,field,H,pose,center=False):
        """Sample features at foot and 1 L forward, in the original camera view.

        All offsets follow fixed desk axes. H maps desk lengths to the source
        640x360 camera grid. 5x downsampling and 28-row vertical padding
        precede the first convolution. Bilinear sampling uses pixel centers.
        """
        with torch.autocast('cuda',enabled=False):
            p = pose.float()
            a = p[:,2]
            forward = torch.stack([-a.sin(),a.cos()],-1)
            ref = torch.stack([p[:,:2],p[:,:2]+forward],1)
            offsets = self.offsets[4:5] if center else self.offsets
            xy = ref[:,:,None,:]+offsets
            uvw = F.pad(xy.flatten(1,2),(0,1),value=1.)@H.float().transpose(1,2)
            u,v,w = uvw.unbind(-1)
            u = (u/w.clamp_min(.01)+.5)/320.-1.
            v = (v/w.clamp_min(.01)+.5-180.)/320.
            grid = torch.stack((u,v),2).reshape(len(p),2,-1,2)
            f = F.grid_sample(field.float(),grid,align_corners=False)
            # Fixed norm prevents a small feature amplitude winning the loss.
            return F.layer_norm(f.permute(0,2,3,1),(32,))

    def receive(self,env,field,H,pose,prev,blocked,quality,old=None,imagined=None):
        stencil = self.neighborhood(field,H,pose)
        z = self.read(env)+self.focus(stencil.flatten(1))
        anchor = stencil[:,:,4] if imagined is None else imagined
        z = z+self.merge(anchor.flatten(1))
        state = self.state(z,pose[:,2],prev,blocked,quality,old)
        return state,stencil

    def imagine(self,env,state,stencil,command):
        action = self.action(command/self.unit)
        tokens = torch.cat([env,state[:,None],action[:,None]],1)
        y = self.predictor(tokens+self.position.to(tokens.dtype))
        context = y[:,64:].flatten(1)
        raw = self.result(context)
        if self.local:
            # Predict which mixture of observed features will describe the
            # next two regions. Neither the executed pose nor H at t+1 is input.
            weight = self.kernel(context).float().view(-1,2,9).softmax(2)
            local = (weight.unsqueeze(-1)*stencil).sum(2)
            return raw,env,local
        if self.arm=='B':
            return raw,env+self.change(y[:,:64]),None
        return raw,env,None

    def simulate(self,env,field,H,pose,state,stencil,commands):
        # Only imagined motion feeds back after the first step. Keep the
        # observed camera and spatial field fixed during each imagined plan.
        outputs,forecasts = [],[]
        for i in range(commands.shape[1]):
            raw,env,code = self.imagine(env,state,stencil,commands[:,i])
            outputs.append(raw.float())
            if self.arm!='E':
                forecasts.append(code if self.local else env)
            if i+1<commands.shape[1]:
                effect = self.effect(raw)
                pose = advance(pose,effect)
                state,stencil = self.receive(env,field,H,pose,effect[:,:3],
                    effect[:,3:].amax(1),torch.ones_like(pose[:,0]),state,code)
        return torch.stack(outputs,1),torch.stack(forecasts,1) if forecasts else None

    def effects(self,raw):
        return self.effect(raw.reshape(-1,5)).reshape(raw.shape)


def load_q(path,device):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    net = WorldQ(checkpoint['arm'])
    net.load_state_dict(checkpoint['state'])
    return net.to(device,memory_format=torch.channels_last).eval()


class Player:
    def __init__(self,path=None,device='cuda'):
        self.device = torch.device(device)
        self.net = load_q(path or DEFAULT,self.device)
        self.reset()

    def reset(self):
        self.agent = None

    @torch.inference_mode()
    def batch(self,packed,H,position,prev_executed,blocked,quality,sequences,old=None):
        def tensor(v):
            return torch.as_tensor(np.asarray(v),device=self.device,dtype=torch.float32)
        x = torch.as_tensor(np.ascontiguousarray(packed),device=self.device)
        h,p,prev,b,q,commands = map(tensor,(H,position,prev_executed,blocked,quality,sequences))
        if x.shape!=(len(p),128,128,10) or commands.ndim!=4 or commands.shape[-1]!=3:
            raise ValueError('Expected full fused frames and [batch,plans,steps,3] commands')
        field,e = self.net.observe(x,p)
        state,stencil = self.net.receive(e,field,h,p,prev,b,q,old)
        n = commands.shape[1]
        shared = [v.repeat_interleave(n,dim=0) for v in (e,field,h,p,state,stencil)]
        raw,_ = self.net.simulate(*shared,commands.flatten(0,1))
        pred = self.net.effects(raw).view(len(p),n,commands.shape[2],5)
        return pred.cpu().numpy(),state

    def forecast(self,packed,H,position,prev_executed,blocked,quality,sequences):
        args = [np.asarray(x)[None] for x in (packed,H,position,prev_executed,blocked,quality,sequences)]
        pred,self.agent = self.batch(*args,self.agent)
        return pred[0]
