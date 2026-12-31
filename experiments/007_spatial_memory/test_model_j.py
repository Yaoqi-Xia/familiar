"""Regression tests for J's frozen boundary, render geometry and state."""
import unittest
import numpy as np
import torch

if __package__:
    from . import (cache_j, data_h, encode_h, feedback_j, model_j as j, prepare_j,
                   runtime_j, scale_i, train_h, train_j, tracks_h)
else:
    import cache_j, data_h, encode_h, feedback_j, model_j as j, prepare_j
    import runtime_j, scale_i, train_h, train_j, tracks_h


class Geometry(unittest.TestCase):
    def test_reference_scale_and_zoom(self):
        m=np.array([4.,0,0,0,-3.,0.])
        charts=np.array([np.eye(3),np.diag([1.5,1.5,1.])])
        p=np.array([[2.,4.],[6.,1.]])
        np.testing.assert_allclose(j.footprint(m,charts,p),[24.,36.],rtol=1e-6)
        np.testing.assert_allclose(j.footprint(m,charts,p),
                                   scale_i.footprint(m,charts,np.vstack([p[:1],p]),24/scale_i.center_scale(m))[1:])

    def test_body_samples(self):
        grid=j.roi(np.array([[319.5,191.5],[999.,0.]]),24.)
        np.testing.assert_array_equal(grid[0,4],0.)
        z=j.pool(torch.ones(2,196,192),torch.from_numpy(grid))
        torch.testing.assert_close(z[0],torch.ones(192))
        torch.testing.assert_close(z[1],torch.zeros(192))

    def test_residual_transport_not_integration(self):
        delta=np.array([[1.2,.1,4],[0.,.8,2],[.0004,0.,1.]])
        old=np.array([40.,79.])
        xy=np.array([34.,51.])
        base=np.array([100.,63.])
        change=feedback_j.transport(old[None],xy[None],delta[None])[0]
        np.testing.assert_allclose(runtime_j.feedback(base,(old,xy,True),delta,.5),base+.5*change)
        np.testing.assert_array_equal(runtime_j.feedback(base,(old,xy,False),delta,1.),base)


class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device='cpu'
        cls.front,cls.tail,cls.motion=j.build(cls.device)
        cls.body=j.Motion(cls.device,True)
        rows=[prepare_j.sample('pilot',i,True) for i in range(2)]
        cls.obs=data_h.stack(rows,cls.device,train_j.KEYS)
        cls.feature=torch.from_numpy(np.stack([np.load(cache_j.cache_file('C0','pilot',i))
                                               for i in range(2)]))

    @torch.no_grad()
    def test_exact_h3_compatibility(self):
        f=self.feature[:,:,:582]
        d=self.obs.copy()
        d['visual']=torch.cat([d['visual'][:,:1],f[:,:,:198]],1)
        d['bank']=d['bank'].clone()
        d['bank'][:,1:,:,7:]=f[:,:-1,198:].reshape(2,95,32,12)
        expected=self.motion.h(d,'H3')[0]
        actual=self.motion(d,f)[0]
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=0)
        torch.testing.assert_close(self.body(d,self.feature)[0],actual,atol=.001,rtol=0)
        size=lambda mod:sum(p.numel() for p in mod.parameters())
        self.assertEqual(size(self.body)-size(self.motion),36864)

    @torch.no_grad()
    def test_no_future_labels_and_streaming(self):
        d=self.obs.copy()
        d['visual']=d['visual'][:,:1]
        base,dia=j.plan(self.body.h,d)
        full=self.body(d,self.feature)[0]
        first=self.body(train_j.slice_data(d,0,33),self.feature[:,:33])
        last=self.body(train_j.slice_data(d,33,96),self.feature[:,33:],first[-1])
        torch.testing.assert_close(torch.cat([first[0],last[0]],1),full,atol=.002,rtol=0)
        altered=dict(d,truth=torch.full_like(d['truth'],float('nan')),bank=d['bank'].clone())
        altered['bank'][:,1:,:,7:]=float('nan')
        x,y=j.plan(self.body.h,altered)
        np.testing.assert_array_equal(base,x)
        np.testing.assert_array_equal(dia,y)
        torch.testing.assert_close(self.body(altered,self.feature)[0],full)

    @torch.no_grad()
    def test_original_encoder(self):
        rgb=cache_j.read_rgb('pilot',0)[:2]
        source=encode_h.Encoder('cpu')
        z=source.encode(rgb)
        raw=cache_j.resized(rgb,None,None,'A')
        y=self.tail(self.front(torch.from_numpy(raw)))
        np.testing.assert_allclose(y.numpy(),z,rtol=0,atol=2.e-5)

    def test_d_weights_receive_gradients(self):
        opt=train_j.configure(self.body,self.tail,1,False)
        d=train_j.slice_data(self.obs,0,8)
        loss,_,_,_=train_j.train_loss(self.body,d,self.feature[:,:8])
        loss.backward()
        self.assertGreater(self.body.h.mix[0].weight.grad[:,213:].norm().item(),0.)
        self.assertFalse(self.body.h.space.scene[0].weight.requires_grad)
        opt.zero_grad(set_to_none=True)

    def test_segmented_objective(self):
        d=train_j.slice_data(self.obs,0,96)
        a=self.feature[:,:,:582]
        ref=train_j.train_loss(self.motion,d,a)[0]
        state=last=None
        total=0.
        for start in (0,32,64):
            loss,_,state,last=train_j.train_loss(self.motion,train_j.slice_data(d,start,start+32),
                a[:,start:start+32],state,last,3. if start==64 else 0.)
            total=total+loss/3
        torch.testing.assert_close(ref,total,atol=.0001,rtol=0.)


@unittest.skipUnless(torch.cuda.is_available(),'GPU replay')
class Stream(unittest.TestCase):
    @torch.inference_mode()
    def test_captured_matches_eager(self):
        frames=cache_j.read_rgb('pilot',0)
        data=prepare_j.sample('pilot',0)
        for arm in ('C','D'):
            ap=runtime_j.Player(arm,folder=j.OUT/'smoke'/arm)
            bp=runtime_j.Player(arm,folder=j.OUT/'smoke'/arm,accelerated=False)
            for player in (ap,bp):
                player.reset(frames[0],data['start'])
            for f,a in zip(frames[1:19],data['motion']):
                x=ap.step(f,a)
                y=bp.step(f,a)
                np.testing.assert_allclose(x['xy'],y['xy'],atol=.005,rtol=0)
                np.testing.assert_allclose(x['foot'],y['foot'],atol=.005,rtol=0)
                self.assertEqual(x['valid'],y['valid'])


if __name__=='__main__':
    unittest.main()
