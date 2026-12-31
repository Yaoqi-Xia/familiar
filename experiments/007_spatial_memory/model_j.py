"""007-J single visual pass. All render inputs come from H3 observations."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import agent_h, body_f, encode_h, runtime_h, tracks_h, vision_g, scale_i
else:
    import agent_h, body_f, encode_h, runtime_h, tracks_h, vision_g, scale_i

OUT = tracks_h.ROOT / 'composite_j'
SEED = 70801
SIZES = {**tracks_h.COUNTS,'fresh':128}


def footprint(m0, chart, q):
    """Project one shared virtual footprint. Keep all commands in centimeters."""
    length = 24. / scale_i.center_scale(m0)
    transform = np.asarray(chart, float) @ scale_i.projection(m0)
    depth = (transform[..., 2, :2]*q).sum(-1)+transform[..., 2, 2]
    diameter = length * np.sqrt(np.abs(np.linalg.det(transform))/np.maximum(depth,1.e-8)**3)
    return np.where((depth > 0) & np.isfinite(diameter), diameter, 0).astype('f')


def render_plan(head, data):
    """Accept only first descriptor, click, executed commands and clean short chart."""
    m0, origin = head.initialize(data['visual'][:,0],data['start'])
    q = origin[:,None] + data['motion'].cumsum(1)
    chart = data['chart'][:,:,0]
    base = agent_h.apply_chart(chart, agent_h.project(q,m0[:,None]))
    return base,m0,q


@torch.no_grad()
def plan(head, data):
    base,m0,q = render_plan(head,data)
    charts = data['chart'][:,:,0].cpu().numpy()
    diam = np.stack([footprint(m,t,p) for m,t,p in zip(m0.cpu().numpy(),charts,q.cpu().numpy())])
    return base.cpu().numpy(),diam


def roi(feet,diameters):
    """Nine fixed bilinear samples on the center and a surrounding square."""
    d = np.asarray(diameters,dtype='f')[...,None]
    center = np.asarray(feet,dtype='f') - d * np.array([0.,.5],dtype='f')
    offsets = np.array([(x,y) for y in (-1,0,1) for x in (-1,0,1)],dtype='f')
    points = center[...,None,:]+.65*d[...,None]*offsets
    grid = (points - np.array([319.5,179.5],dtype='f'))/320.
    inside = (np.abs(grid)<=np.array([1,126/224])).all(-1,keepdims=True)
    return np.where(inside & (d[...,None]>0),grid,2.).astype('f')


def pool(tokens,grid):
    features = tokens.transpose(1,2).reshape(-1,192,14,14)
    x = F.grid_sample(features.float(),grid.float().reshape(-1,1,9,2),align_corners=False)
    return x[:,:,0].mean(-1)


class Front(nn.Module):
    """Frozen CNN, first four ViT blocks and center sample for offline caches."""
    def __init__(self,src):
        super().__init__()
        self.enc=src.net.encoder
        self.enc.blocks=self.enc.blocks[:4]

    def forward(self,x):
        x=F.pad(x.permute(0,3,1,2).float()/127.5-1.,(0,0,49,49),value=-1.)
        fine=self.enc.stem(x)
        local=fine[:,:,27:29,27:29].float().mean((2,3))
        tokens=self.enc.patch(fine).flatten(2).transpose(1,2)
        tokens=tokens+self.enc.position.to(tokens.dtype)
        for layer in self.enc.blocks:
            tokens=layer(tokens)
        return torch.cat([tokens.float(),F.pad(local,(0,128))[:,None]],1)


class Readout(nn.Module):
    """F1 in the current frame. Return both the global and delayed local reads."""
    def __init__(self,src):
        super().__init__()
        self.blocks=src.net.encoder.blocks[4:]
        self.norm=src.net.encoder.norm
        self.init=src.net.initializer
        self.f1=src.readout
        self.register_buffer('loc',src.net.coords[:,27:29,27:29].mean((1,2)))

    def forward(self,prefix,grid=None,global_pool=False):
        x=prefix[:,:196]
        for layer in self.blocks:
            x=layer(x)
        x=self.norm(x)
        coarse=x.view(-1,14,14,192)[:,6:8,6:8].mean((1,2))
        ref=self.init(torch.cat([prefix[:,196,:64].float(),coarse.float(),self.loc.expand(len(x),32)],1))
        center=self.f1.center.expand(len(x),2)
        c,_=vision_g.body_context(self.f1,x,ref[:,None],center)
        m=vision_g.coefficients(self.f1,c,center-center)
        local=self.f1.compress(x.view(-1,14,14,192)[:,4:11:2,::2])
        local=F.interpolate(local.permute(0,3,1,2).float(),size=(4,8),mode='bilinear')
        parts=[m,c.float(),local.permute(0,2,3,1).flatten(1)]
        if grid is not None:
            parts.append(x.float().mean(1) if global_pool else pool(x,grid))
        return torch.cat(parts,1)


class Motion(nn.Module):
    """The H3 branch with optional zero-initialized extra columns in mix."""
    def __init__(self,device,body=False):
        super().__init__()
        self.h=runtime_h.restore(tracks_h.OUT,'H3',device)
        if body:
            orig=self.h.mix[0]
            extra=nn.Linear(405,192,device=device)
            with torch.no_grad():
                extra.weight.zero_()
                extra.weight[:,:213].copy_(orig.weight)
                extra.bias.copy_(orig.bias)
            self.h.mix[0]=extra

    def forward(self,d,features,state=None):
        h=self.h
        a=d['motion']
        b,t=a.shape[:2]
        if state is None:
            m0,origin=h.initialize(d['visual'][:,0],d['start'])
            previous,carry,grid=0.,None,d['bank'][:,:1,:,7:]
        else:
            m0,origin,previous,carry,grid=state
        disp=a.cumsum(1)+previous
        q=origin[:,None]+disp
        chart=d['chart'][:,:,0]
        base=agent_h.apply_chart(chart,agent_h.project(q,m0[:,None]))
        m,view=h.space.geometry(features[...,:198])
        code=h.action(a)-h.action(torch.zeros_like(a))
        local=features[...,198:582].reshape(b,t,32,12)
        bank=torch.cat([d['bank'][...,:7],torch.cat([grid,local[:,:-1]],1)],-1)
        packed,flags=h.space.match(bank)
        obs,idx=h.space.read(packed,flags,view)
        cue=F.pad(d['cue'][...,:1],(0,3))
        fields=[view,h.local(obs),h.local(torch.zeros_like(obs)),h.motion(code),
                (chart.flatten(-2)/h.norm).clamp(-5,5),cue,q/60.,
                (m-h.space.prior)/h.space.scale,
                ((m0-h.space.prior)/h.space.scale)[:,None].expand(-1,t,-1),disp/60.]
        if features.size(-1)>582:
            fields.append(features[...,582:])
        context=h.mix(torch.cat(fields,-1))
        token,carry=h.memory(context,carry)
        correction=h.correct(torch.cat([context,token],-1)).float()
        xy=base+64.*torch.tanh(correction[...,:2]/6.)
        return xy,correction[...,2],flags,idx,(m0,origin,disp[:,-1:],carry,local[:,-1:])


def build(device='cuda',body=False):
    vision_g.prepare()
    src=encode_h.Encoder(device)
    tail=Readout(src).to(device)
    return Front(src).to(device).eval(),tail.eval(),Motion(device,body).eval()


def valid(xy,conf,cue):
    return ((xy>=0).all(-1) & (xy<=[639,359]).all(-1) & (conf>=.05) & (cue[...,0]>=6/32))
