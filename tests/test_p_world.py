"""Unit contracts for 007-P without camera, simulator, training data or GPU."""
from importlib import import_module
from pathlib import Path
import tempfile
import unittest
import math

import numpy as np
import torch

from runtime.world_p import World, WorldPlayer, TURN, lattice, sample

advance = import_module("experiments.007_spatial_memory.dataset_p").advance


class TestWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(340)

    def test_orientation_and_invalid_regions(self):
        # Source x increases right, y increases down. A positive quarter turn
        # brings the point left of the body to the top of the local crop.
        im = torch.zeros((1,360,640,3),dtype=torch.uint8)
        im[:,174:186,282:294,0] = 255
        pos = torch.tensor([[0.,0.,0.],[0.,0.,math.pi/2],[25.,0.,0.]])
        h = torch.tensor([[[32.,0.,320.],[0.,-32.,180.],[0.,0.,1.]]]).expand(3,-1,-1)
        ids = torch.zeros(3,dtype=torch.long)
        a = sample(im,ids,h,pos,lattice('cpu'),False)
        b = sample(im,ids,h,pos,lattice('cpu'),True)
        self.assertTrue(torch.equal(a[0],a[1]))
        self.assertTrue(torch.equal(a[0],b[0]))
        self.assertEqual(float(a[1,0,64,48]),1.)
        self.assertEqual(float(b[1,0,48,64]),1.)
        self.assertEqual(float(b[1,0,64,48]),-1.)
        self.assertEqual(int(b[2].count_nonzero()),0)

    def test_execute_before_turn(self):
        poses = torch.tensor([[1.,2.,math.pi/2],[0.,0.,math.pi]])
        actions = torch.tensor([[0.,.25,TURN],[0.,-.25,0.]])
        end = advance(poses,actions)
        torch.testing.assert_close(end[:,:2],torch.tensor([[.75,2.],[0.,.25]]))
        torch.testing.assert_close(end[:,2],poses[:,2]+actions[:,2])

    def test_model_shapes_and_causal_inputs(self):
        model = World().eval()
        x = torch.randn(2,4,128,128)
        e = model.encode(x)
        self.assertEqual(e.shape,(2,64,128))
        z = model.read(e)
        zero = torch.zeros(2)
        agent = model.state(z,zero,torch.zeros(2,3),zero,zero+1)
        self.assertEqual(agent.shape,(2,128))
        moves = torch.rand(2,4,3)*.2
        y = model.rollout(e,agent,zero,moves)
        moves[:,1:] *= -1
        revised = model.rollout(e,agent,zero,moves)
        torch.testing.assert_close(y[:,0],revised[:,0])
        torch.testing.assert_close(z,model.read(e))
        self.assertEqual(y.shape,(2,4,5))
        self.assertTrue(bool(((y[:,:,3:]>=0)&(y[:,:,3:]<=1)).all()))

    def test_probe_is_detached(self):
        model = World()
        e = torch.randn(2,64,128,requires_grad=True)
        h = torch.randn(2,128,requires_grad=True)
        pred,output = model.predict(e,h,torch.randn(2,3),probe=True)
        output.sum().backward()
        self.assertIsNone(e.grad)
        self.assertIsNone(h.grad)
        self.assertTrue(all(w.grad is None for w in model.predictor.parameters()))
        self.assertTrue(all(w.grad is not None for w in model.result.parameters()))
        pred.square().mean().backward()
        self.assertIsNotNone(h.grad)

    def test_branches_do_not_change_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.pt'
            torch.save(dict(args={},view='B',state=World().state_dict()),path)
            reader = WorldPlayer(path,'cpu')
        args = [np.zeros((360,640,3),np.uint8),np.eye(3),[0,0,0],[0,0,0],False,True]
        sequence = np.array([[[.1,.2,0.],[0.,0.,TURN]],[[0.,0.,TURN],[.1,.2,0.]]])
        pred = reader.forecast(*args,sequence)
        state = reader.agent.clone()
        reader.reset()
        step = reader.step(*args,sequence[:1,0])
        np.testing.assert_allclose(step,pred[:1,0],atol=1e-6)
        torch.testing.assert_close(state,reader.agent)
        reader.reset()
        self.assertIsNone(reader.agent)

    def test_geo_validity_mask(self):
        im = torch.ones((1,360,640,4),dtype=torch.uint8)
        im[...,3] = 0
        h = torch.tensor([[[16.,0.,320.],[0.,-16.,180.],[0.,0.,1.]]])
        geo = sample(im,torch.tensor([0]),h,torch.zeros((1,3)),lattice('cpu'))
        self.assertEqual(geo.abs().sum().item(),0.)


if __name__=='__main__':
    unittest.main()
