"""Small, camera-free checks on Q actor geometry, target isolation and branch memory."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from runtime.world_q import Player,WorldQ,image_input,advance

trainer = import_module('experiments.007_spatial_memory.train_q')
evaluator = import_module('experiments.007_spatial_memory.evaluate_q')


class QWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(777)
        cls.H = torch.tensor([[[20.,0.,319.5],[0.,-20.,179.5],[0.,0.,1.]]])

    def test_yaw_does_not_rotate_sensor(self):
        x = torch.randn(2,128,128,10)
        x[1] = x[0]
        x[...,9] = 1
        pos = torch.tensor([[1.,2.,0.],[1.,2.,1.57]])
        before = image_input(x,pos)
        torch.testing.assert_close(before[0],before[1])
        pos[1,0] += 1.
        after = image_input(x,pos)
        torch.testing.assert_close(after[:,:3],before[:,:3])
        torch.testing.assert_close(after[:,4:],before[:,4:])
        self.assertAlmostEqual(float((before[1,3]-after[1,3]).median()),.125,places=5)
        x[...,9] = 0
        self.assertFalse(image_input(x,pos)[:,3:].any())
        torch.testing.assert_close(image_input(x,pos,True),before[:,:3])

    def test_forward_query_is_desk_aligned(self):
        net = WorldQ()
        # 20 px/L in the original gives two cells per L in the first CNN layer.
        field = torch.randn(1,32,64,64)
        poses = torch.tensor([[0.,0.,0.],[0.,0.,np.pi/2],[0.,1.,0.],[-1.,0.,0.]])
        patch = net.neighborhood(field.expand(4,-1,-1,-1),self.H.expand(4,-1,-1),poses)
        torch.testing.assert_close(patch[0,0],patch[1,0])
        torch.testing.assert_close(patch[0,1],patch[2,0])
        torch.testing.assert_close(patch[1,1],patch[3,0],atol=2e-5,rtol=1.e-5)
        point = advance(poses[:1],torch.tensor([[0.,.25,np.pi/2]]))
        torch.testing.assert_close(point[0,:2],torch.tensor([0.,.25]))

    def test_plans_share_history_only(self):
        x = np.random.default_rng(730).normal(size=(128,128,10)).astype('f')
        x[...,9] = 1
        args = [x,self.H[0].numpy(),[0,0,0],[0,0,0],False,True]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            torch.save(dict(arm='C',state=WorldQ().state_dict()),path)
            player = Player(path,'cpu')
        choices = np.zeros((4,8,3),'f')
        choices[0,:,0] = .25
        baseline = player.forecast(*args,choices)
        state = player.agent.clone()
        player.reset()
        choices[:,1:] = -.1
        repeat = player.forecast(*args,choices)
        torch.testing.assert_close(state,player.agent)
        np.testing.assert_allclose(baseline[:,0],repeat[:,0],atol=1.e-6)
        self.assertEqual(baseline.shape,(4,8,5))
        self.assertGreater(np.max(abs(baseline[:,1:]-repeat[:,1:])),0)

    def test_comparison_arms(self):
        pos = torch.zeros(2,3)
        for arm in 'ABCDE':
            net = WorldQ(arm)
            x = torch.randn(2,128,128,10)
            field,e = net.observe(x,pos)
            h = self.H.expand(2,-1,-1)
            state,patch = net.receive(e,field,h,pos,pos,pos[:,0],pos[:,0]+1)
            raw,latent = net.simulate(e,field,h,pos,state,patch,torch.zeros(2,2,3))
            self.assertEqual(raw.shape,(2,2,5))
            self.assertEqual(net.gru is None,arm=='D')
            if arm=='E':
                self.assertIsNone(latent)
            else:
                self.assertEqual(latent.shape,(2,2,64,128) if arm=='B' else (2,2,2,32))

    def test_identical_outcomes_need_no_separation(self):
        target = torch.randn(8,1,2,32)
        target[2:4] = target[:2]
        loss,mse,copy = trainer.transition_loss(target,target,target,torch.ones(8,1,2),True)
        self.assertEqual(float(loss+mse+copy),0.)

    def test_evaluation_rejects_borders(self):
        p = torch.tensor([[0.,8.8,0.],[0.,0.,0.]])
        keep = evaluator.in_frame(self.H.expand(2,-1,-1),p)
        self.assertEqual(keep.tolist(),[[True,False],[True,True]])


if __name__=='__main__':
    unittest.main()
