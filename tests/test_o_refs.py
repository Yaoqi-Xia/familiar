"""Checks for the simulation-only 007-O2 weighted registration control."""
from importlib import import_module
import unittest
import numpy as np

o = import_module('experiments.007_spatial_memory.refs_o')


class RefFitTests(unittest.TestCase):
    def setUp(self):
        self.points = np.stack(np.meshgrid(np.arange(40,640,80),np.arange(36,360,72)),
                               axis=-1).reshape(-1,2).astype(float)

    def test_exact_projective_solution(self):
        true = np.array([[1.,.009,2.],[-.02,1.,-1.],[.00004,-.00003,1.]])
        target = o.wide_m5.ref.project(true,self.points)
        initial = true.copy()
        initial[0,2] += .35
        result = o.weighted(self.points,target,np.linspace(.15,1.,40),initial,np.eye(3))
        np.testing.assert_allclose(result,true,atol=1.e-8)

    def test_weights_and_outlier_rejection(self):
        target = self.points.copy()
        target[::2,0] += .8
        target[-1,1] += 80.
        weights = np.ones(40)
        equal = o.weighted(self.points,target,weights,np.eye(3),np.eye(3))
        weights[::2] = .15
        soft = o.weighted(self.points,target,weights,np.eye(3),np.eye(3))
        def error(h):
            p = o.wide_m5.ref.project(h,self.points)
            return np.mean(np.linalg.norm(p-self.points,axis=1))
        self.assertLess(error(soft),error(equal)*.5)
        self.assertGreater(error(soft),0.)

    def test_rank_deficiency_retains_baseline(self):
        bad = np.ones((40,2),float)
        h = np.eye(3)
        self.assertIs(o.weighted(bad,bad,np.ones(40),h,h),h)


if __name__ == '__main__':
    unittest.main()
