"""CPU checks for the compact geometry, E3 safety rules and temporal isolation."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from . import base_m as base, match_m as local, replay_m as run
else:
    import base_m as base, match_m as local, replay_m as run


def example(dx=3.,dy=0.,confidence=.96):
    return np.array([[dx,dy,confidence,6.,12.,.8,1.]],dtype='f')


class LocalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base.vision_g.prepare()

    def test_no_recurrent_modules(self):
        net = base.load('cpu')
        self.assertEqual(sum(x.numel() for x in net.parameters()),22342)
        self.assertFalse(any(isinstance(m,torch.nn.RNNBase) for m in net.modules()))
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        self.assertEqual(set(dict(net.named_children())),{'scene','calibrate'})

    def test_exact_motion_and_scale(self):
        mapping = torch.tensor([[4.,0.,0.,0.,-4.,0.]])
        start = torch.tensor([[319.5,179.5]])
        charts = torch.eye(3).repeat(1,3,1,1)
        charts[0,1:,0,2] = 12.
        commands = np.array([[[2.,0.],[0.,3.],[-1.,0.]]])
        xy,first,size = base.paths_for(mapping,start,commands,charts)
        np.testing.assert_allclose(first[0]-base.geo.CENTER,[[0,0],[48,0],[48,-72],[24,-72]])
        np.testing.assert_allclose(xy[0,-1]-base.geo.CENTER,[36,-72])
        np.testing.assert_allclose(size[0],24.)

    def test_current_point_in_earlier_frame(self):
        grid = np.random.default_rng(42).integers(0,255,(360,640),dtype=np.uint8)
        frames = [grid]*34
        first = np.column_stack([np.arange(33.)+172,np.full(33,180.)])
        chart = np.tile(np.eye(3),(33,1,1))
        chart[:15,0,2] = 40.
        chart[15:,0,2] = 90.
        center = first+chart[:,:2,2]
        refs,points = run.recent_refs(frames,first,center,chart,[15]*33)
        np.testing.assert_array_equal(refs,np.repeat([0,15,30],[15,15,3]))
        np.testing.assert_allclose(points[15:30],first[15:30]+[40,0])
        self.assertNotEqual(points[15,0],center[14,0])
        self.assertTrue((refs < np.arange(1,34)).all())
        other,_ = run.recent_refs(frames,first,center,chart,[2]*33)
        self.assertEqual(other.max(),0)
        flat = [np.zeros_like(grid)]*34
        other,_ = run.recent_refs(flat,first,center,chart,[31]*33)
        self.assertEqual(other.max(),0)

    def test_strict_guards(self):
        center = np.array([[120.,151.]])
        e = example()
        pred,yes = local.output(center,e,local.POLICIES[2])
        self.assertTrue(yes[0])
        np.testing.assert_allclose(pred[0]-center[0],[2.88,0.])
        for col,x in [(0,6.1),(2,.89),(3,2.9),(4,9.9),(5,1.51),(6,0)]:
            new = e.copy()
            new[0,col] = x
            q,ok = local.output(center,new,local.POLICIES[2])
            self.assertFalse(ok[0])
            np.testing.assert_array_equal(q,center)

    def test_outside_fallback_and_future_rejection(self):
        frames = [np.ones((360,640),np.uint8)]*3
        kw = dict(net=None,frames=frames,current=np.array([1,2]),refs=np.array([0,0]),
                  points=np.array([[15,40],[32,32]]),centers=np.array([[80,90],[-1,60]]))
        e,calls = local.evidence(**kw)
        self.assertEqual(calls,0)
        self.assertFalse(e[:,local.VALID].any())
        kw['refs'][0] = 2
        with self.assertRaises(ValueError):
            local.evidence(**kw)

    def test_no_recursion_and_no_oracle_in_deployable_answers(self):
        p = np.full((4,2),100.,dtype='f')
        a = np.vstack([example(3),example(4,confidence=.1),example(20.)])
        b = np.vstack([example(1),example(5.),example(11.)])
        info = dict(xy=p,initial=a,near=b,oracle=a.copy(),refs=np.array([0,1,1]))
        policy = local.POLICIES[2]
        one = run.combine(info,policy)
        np.testing.assert_array_equal(one['D_ref'],[0,1,1])
        np.testing.assert_array_equal(one['D_accept'],[True,True,False])
        np.testing.assert_allclose(one['D'][1:,0],[102.88,104.8,100.])
        info['oracle'] *= 0.
        two = run.combine(info,policy)
        for arm in ('M0','B','C','R','D'):
            np.testing.assert_array_equal(one[arm],two[arm])
        self.assertFalse(np.array_equal(one['O'],two['O']))
        a[0]=0
        np.testing.assert_array_equal(run.combine(info,policy)['D'][2:],one['D'][2:])

    def test_bidirectional_query_at_candidate_not_coarse_position(self):
        frames = [np.random.default_rng(32).integers(0,255,(360,640),dtype=np.uint8)]*2
        p = np.array([[250.,142.]])
        with patch.object(local,'query',side_effect=[example()[:,:4],np.array([[0.,0.]])]) as net:
            ev,calls = local.evidence(None,frames,np.array([1]),np.array([0]),p,p)
        self.assertEqual(calls,2)
        self.assertEqual(ev[0,local.FB],0.)
        np.testing.assert_array_equal(net.call_args_list[1].args[1][0],local.crop(frames[1],p[0]+[3,0],64))

    def test_lock_and_validation_replay(self):
        lock = json.loads((base.OUT/'lock.json').read_text())
        self.assertEqual(lock['sources'],run.version())
        self.assertEqual(lock['selection'],min(range(len(lock['candidates'])),
                         key=lambda i:lock['candidates'][i]['cost']))
        with np.load(base.paths.path(base.OUT/'pred'/'val',0)) as pred:
            with np.load(base.paths.path(base.OLD/'pred'/'val',0)) as old:
                np.testing.assert_allclose(pred['M0'],old['P1_raw'],atol=.005,rtol=0)
            for arm in ('C','R','D'):
                acc = pred[arm+'_accept']
                np.testing.assert_array_equal(pred[arm][1:][~acc],pred['M0'][1:][~acc])
                self.assertLessEqual(base.geo.norm(pred[arm]-pred['M0']).max(),lock['policy']['limit']+.001)


if __name__=='__main__':
    unittest.main()
