"""007-P: compact action-conditioned JEPA and read-only rollout interface.

One observation per 0.2 s. Local coordinates are right and forward. Positive
yaw turns left from desk +Y. No hidden body landmarks or training labels.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


OUT = Path(__file__).resolve().parents[1]/'runs/007_spatial_memory/world_p'
DEFAULT = OUT/'models/B_E_71001.pt'
TURN = math.pi/12
UNITS = (.25,.25,TURN)
D = 128


def lattice(device):
    v = (torch.arange(128,device=device)-63.5)/16.
    y,x = torch.meshgrid(-v,v,indexing='ij')
    return torch.stack((x.flatten(),y.flatten(),torch.ones_like(x).flatten()))


def sample(images,ids,h,pos,grid,body=True):
    """Pick pixels directly in source RGB. A and B differ only by crop yaw.

    images: [frames,360,640,3] uint8. On the geometry-only arm RGB is
    replaced by signed height, slope and confidence, with validity in byte 3.
    """
    x,y,t = pos.float().unbind(-1)
    if not body:
        t = torch.zeros_like(t)
    c,s = t.cos(),t.sin()
    a,b = h[:,:,0],h[:,:,1]
    transform = torch.stack((a*c[:,None]+b*s[:,None],b*c[:,None]-a*s[:,None],
                             a*x[:,None]+b*y[:,None]+h[:,:,2]),dim=2)
    u,v,w = (transform@grid).unbind(1)
    u = (u/w.clamp_min(.01)).round()
    v = (v/w.clamp_min(.01)).round()
    valid = (w>.05)&(u>=0)&(u<640)&(v>=0)&(v<360)
    index = (ids[:,None]*230400 + torch.where(valid,v*640+u,0).long()).flatten()
    pixels = images.view(-1,images.shape[-1]).index_select(0,index).view(len(ids),-1,images.shape[-1])
    if images.shape[-1]==4:
        valid = valid & (pixels[:,:,3]>0)
    rgb = pixels[:,:,:3].float()/127.5-1.
    mask = valid.unsqueeze(-1)
    crop = torch.cat([rgb*mask,mask.float()],-1)
    return crop.view(-1,128,128,4).permute(0,3,1,2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,D*3)
        self.output = nn.Linear(D,D)
        self.ff = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))

    def forward(self,x):
        b,n,_ = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,n,3,4,32).permute(2,0,3,1,4).unbind()
        v = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,D)
        x = x+self.output(v)
        return x+self.ff(x)


class World(nn.Module):
    """B_E is the primary model. 'direct' bypasses memory and world prediction."""
    def __init__(self,memory=True,direct=False):
        super().__init__()
        layers = []
        for inp,out in [(4,32),(32,64),(64,96),(96,D)]:
            layers.extend([nn.Conv2d(inp,out,4,2,1,bias=False),
                           nn.GroupNorm(4,out),nn.SiLU()])
        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(D)
        self.read = nn.Sequential(nn.Linear(D,8),nn.Flatten(),nn.Linear(512,D),nn.LayerNorm(D))
        self.body = nn.Sequential(nn.Linear(D+8,D),nn.SiLU())
        self.gru = nn.GRUCell(D,D) if memory else None
        self.action = nn.Sequential(nn.Linear(3,64),nn.GELU(),nn.Linear(64,D))
        self.direct = direct
        self.register_buffer('unit',torch.tensor(UNITS))
        if not direct:
            self.position = nn.Parameter(torch.randn(1,66,D)*.15)
            self.predictor = nn.Sequential(Attention(),Attention(),nn.LayerNorm(D))
            self.change = nn.Linear(D,D)
        self.result = nn.Sequential(nn.Linear(2*D,D),nn.SiLU(),nn.Linear(D,5))

    def encode(self,x):
        e = self.encoder(x).flatten(2).transpose(1,2)
        return self.norm(e)

    def state(self,z,angle,prev,blocked,quality,old=None):
        """The deployment intent coordinate z does not encode the previous action."""
        motion = prev/self.unit
        internal = torch.stack((angle.sin(),angle.cos(),motion[:,:2].norm(dim=1),
                                blocked.float(),quality.float()),1)
        b = self.body(torch.cat((z,motion,internal),dim=1))
        return self.gru(b,old) if self.gru is not None else b

    def predict(self,e,agent,requested,probe=False):
        token = self.action(requested/self.unit)
        if self.direct:
            return e,self.result(torch.cat([agent,token],1))
        tokens = torch.cat((e,agent[:,None],token[:,None]),1)
        y = self.predictor(tokens+self.position.to(tokens.dtype))
        # Predict changes in local observation space. Identity is a measured control.
        ahead = e+self.change(y[:,:64])
        context = y[:,64:].flatten(1)
        return ahead,self.result(context.detach() if probe else context)

    def effect(self,raw):
        return torch.cat((raw[:,:3].float()*self.unit,raw[:,3:].float().sigmoid()),1)

    def rollout(self,e,agent,angle,commands):
        forecasts = []
        for i in range(commands.shape[1]):
            e,raw = self.predict(e,agent,commands[:,i])
            effect = self.effect(raw)
            forecasts.append(effect)
            if i+1<commands.shape[1]:
                angle = angle+effect[:,2]
                agent = self.state(self.read(e),angle,effect[:,:3],
                                   effect[:,3:].amax(1),torch.ones_like(angle),agent)
        return torch.stack(forecasts,dim=1)


def load_world(path,device):
    data = torch.load(path,map_location='cpu',weights_only=True)
    net = World(**data['args'])
    net.load_state_dict(data['state'])
    return net.to(device,memory_format=torch.channels_last).eval(),data['view']


class WorldPlayer:
    """Persistent memory advances once per observation. Imagined branches stay private."""
    def __init__(self,path=None,device='cuda'):
        self.device = torch.device(device)
        self.net,self.view = load_world(path or DEFAULT,self.device)
        if self.view not in ('A','B'):
            raise ValueError('The live player requires a clean RGB model')
        self.grid = lattice(self.device)
        self.reset()

    def reset(self):
        self.agent = None

    @torch.inference_mode()
    def forecast(self,rgb640,H,position,prev_executed,blocked,quality,sequences):
        def tensor(a):
            return torch.as_tensor(np.asarray(a),device=self.device,dtype=torch.float32)
        seq = tensor(sequences)
        if seq.ndim!=3 or seq.shape[-1]!=3 or not seq.shape[1]:
            raise ValueError('Expected [candidates,steps,3] commands')
        n = len(seq)
        pos = tensor(position).reshape(1,3)
        rgb = torch.as_tensor(np.ascontiguousarray(rgb640),device=self.device)
        if rgb.shape!=(360,640,3) or rgb.dtype!=torch.uint8:
            raise ValueError('Expected an unmodified 640 x 360 RGB8 image')
        img = sample(rgb[None],torch.zeros(1,dtype=torch.long,device=self.device),
                     tensor(H)[None],pos,self.grid,self.view=='B')
        e = self.net.encode(img)
        self.agent = self.net.state(self.net.read(e),pos[:,2],tensor(prev_executed).reshape(1,3),
                                    tensor([blocked]),tensor([quality]),self.agent)
        return self.net.rollout(e.expand(n,-1,-1),self.agent.expand(n,-1),
                                pos[:,2].expand(n),seq).cpu().numpy()

    def step(self,rgb640,H,position,prev_executed,blocked,quality,commands):
        return self.forecast(rgb640,H,position,prev_executed,blocked,quality,
                             np.asarray(commands)[:,None,:])[:,0]
