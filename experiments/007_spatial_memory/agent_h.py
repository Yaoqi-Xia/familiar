"""H2--H5 paired heads. Raw pose, depth, masks, visibility and labels are never arguments."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('H1','H2','H3','H4','H5i','H5n')
ACTIVE=ARMS[1:]


def dense(n,h,k):
    return nn.Sequential(nn.Linear(n,h), nn.SiLU(),nn.Linear(h,k))


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)


def local_position(pixel,m):
    """Inverse projection of a single initial placement into a chart around image center."""
    x,y=pixel[...,0]-319.5,pixel[...,1]-179.5
    a,b,c,d,e,f=m.unbind(-1)
    ux,uy,vx,vy=a-c*x,b-c*y,d-f*x,e-f*y
    det=(ux*vy-uy*vx).clamp_max(-.75)
    q=torch.stack([(x*vy-y*vx)/det,(y*ux-x*uy)/det],-1)
    return q.clamp(-200,200)


def apply_chart(chart, base):
    xy=(chart[...,:2,:2]@base.unsqueeze(-1)).squeeze(-1)+chart[...,:2,2]
    z=(chart[...,2,:2]*base).sum(-1,keepdim=True)+chart[...,2,2:]
    return (xy/z.clamp_min(.18)).clamp(-1280,1920)


def project(q,m):
    v=q[...,:1]*m[...,:3]+q[...,1:]*m[...,3:]
    p=v[...,:2]/(1.+v[...,2:]).clamp_min(.20)
    return torch.stack([p[...,0]+319.5,p[...,1]+179.5],-1)


class Space(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('prior',torch.tensor([4.,0.,0.,0.,-3.,.007]))
        self.register_buffer('scale',torch.tensor([2.,1.,.004,1.1,1.4,.005]))
        self.scene=nn.Sequential(nn.Linear(192,64),nn.LayerNorm(64),nn.SiLU())
        self.calibrate=dense(70,128,6)
        zero(self.calibrate[-1])
        self.spatial=dense(19,32,32)
        self.accept=nn.Linear(32,2)
        self.embed=nn.Linear(32,192)
        self.query=nn.Linear(64,32)

    def geometry(self,features):
        v=self.scene(features[...,6:])
        coeff=features[...,:6]
        delta=self.calibrate(torch.cat([v,(coeff-self.prior)/self.scale],-1))
        return coeff+delta.float().tanh()*self.scale,v

    def match(self,bank):
        # A 32-location current bank. The historical bank uses the same projection.
        e=self.spatial(bank)
        flags=self.accept(e)
        return e, flags

    def read(self,e,flags,v):
        score=(e*self.query(v).unsqueeze(-2)).sum(-1)/6.+F.logsigmoid(flags).sum(-1)
        values,idx=score.topk(8,dim=-1)
        chosen=e.gather(-2,idx.unsqueeze(-1).expand(*idx.shape,32))
        # Linear embedding commutes with a normalized weighted average.
        return self.embed((chosen*values.softmax(-1).unsqueeze(-1)).sum(-2)),idx


class Memory(nn.Module):
    """A GRU Agent Token reads scene evidence and eight gated, persistent 192-d slots."""
    def __init__(self):
        super().__init__()
        self.write=nn.Linear(192,8)
        self.cell=nn.GRU(192,192,batch_first=True)
        self.query=nn.Linear(192,8)
        self.gate=nn.Linear(384,192)

    def forward(self,x,state=None,ablate=False):
        history,total,weight=(None,None,None) if state is None else state
        agent,last=self.cell(x.contiguous(),history)
        w=self.write(x).sigmoid().float()
        values=(w[...,None]*x.float().unsqueeze(-2)).cumsum(1)
        amount=w.cumsum(1)
        if total is not None:
            values=values+total
            amount=amount+weight
        slots=values/amount[...,None].clamp_min(.01)
        read=(slots*self.query(agent).softmax(-1)[...,None]).sum(-2)
        gain=self.gate(torch.cat([read,agent],-1)).sigmoid()
        updated=agent+gain*read
        carry=(last,values[:,-1:].clone(),amount[:,-1:].clone())
        return (agent if ablate else updated),carry


class Agent(nn.Module):
    """F2 command encoder plus a learned visual correction to the planar estimate."""

    def __init__(self,f2):
        super().__init__()
        self.space=Space()
        self.memory=Memory()
        self.action=deepcopy(f2.action).requires_grad_(False)
        self.latent=deepcopy(f2.decode).requires_grad_(True)
        self.register_buffer('center',torch.tensor([319.5,179.5]))
        self.register_buffer('norm',torch.tensor([1.,1.,320.,1.,1.,180.,.002,.002,1.]))
        self.local=nn.Linear(192,48)
        self.motion=nn.Linear(192,24)
        self.mix=nn.Sequential(nn.Linear(64+48*2+24+9+4+2+6+6+2,192),nn.LayerNorm(192),nn.SiLU())
        self.direct=dense(192,128,3)
        self.correct=dense(384,128,3)
        self.neural=nn.Sequential(nn.Linear(384,192),nn.SiLU(),nn.Linear(192,128),
                                  nn.SiLU(),nn.Linear(128,3))
        zero(self.correct[-1])
        zero(self.direct[-1])

    def initialize(self,visual,click):
        m,_=self.space.geometry(visual)
        # Only metric coordinates in the arbitrary first-view chart survive this call.
        return m,local_position(click,m)

    def forward(self,data,arm,state=None,ablate=False):
        v=data['visual']
        steps=data['motion']
        b,t=steps.shape[:2]
        past=arm in ('H4','H5i','H5n')
        if state is None:
            m0,origin=self.initialize(v[:,0],data['start'])
            carry=None
            prev=0.
        else:
            m0,origin,prev,carry=state
        m,view=self.space.geometry(v[:,-t:])
        actions=self.action(steps)-self.action(torch.zeros_like(steps))
        latent=arm=='H5i'
        total=(actions.float() if latent else steps).cumsum(1)+prev
        displacement=self.latent(total).float() if latent else total
        q=origin[:,None]+displacement
        cue=data['cue']
        chart=data['chart'][:,:,int(past)]
        if not past:
            cue=torch.cat([cue[...,:1],torch.zeros_like(cue[...,1:])],-1)
        packed,flags=self.space.match(data['bank'])
        obs,idx=self.space.read(packed,flags,view)
        if past:
            if 'key' in data:
                old,oflags=self.space.match(data['key'])
            else:
                select=data['reference'][...,None,None]
                old=packed.gather(1,select.expand(-1,-1,32,32))
                oflags=flags.gather(1,select.expand(-1,-1,32,2))
            archive,_=self.space.read(old,oflags,view)
        else:
            archive=torch.zeros_like(obs)
        # Include the current appearance and its locally inferred motion scale.
        inputs=[view,self.local(obs),self.local(archive),self.motion(actions),
                (chart.flatten(-2)/self.norm).clamp(-5,5),cue,q/60.,
                (m-self.space.prior)/self.space.scale,
                ((m0-self.space.prior)/self.space.scale)[:,None].expand(-1,t,-1),
                displacement/60.]
        context=self.mix(torch.cat(inputs,-1))
        if arm=='H2':
            correction=self.direct(context)
        else:
            token,carry=self.memory(context,carry,ablate)
            head=self.neural if arm=='H5n' else self.correct
            correction=head(torch.cat([context,token],-1))
        if arm=='H5n':
            xy=self.center+correction[...,:2].float()*160
        else:
            # Chart registration updates the whole plane. No current birth reference.
            point=project(q,m0[:,None])
            xy=apply_chart(chart,point)+64.*torch.tanh(correction[...,:2].float()/6.)
        state=(m0,origin,total[:,-1:].clone(),carry)
        return xy,correction[...,2].float(),flags,idx,state,displacement
