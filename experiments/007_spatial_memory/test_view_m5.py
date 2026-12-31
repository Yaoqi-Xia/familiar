"""Projection, reference isolation and causal invariants of the 007-M5 replay."""
import unittest
import numpy as np

if __package__:
    from . import benchmark_m5, replay_m5, scale_i as geo, view_m5 as view
else:
    import benchmark_m5, replay_m5, scale_i as geo, view_m5 as view


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([[123.,60.],[278.,233.],[424.,135.]])
        self.m = np.array([[26.,2.,.02,1.,-20.,-.03],
                           [18.,2.,.02,2.,-16.,-.03],
                           [24.,5.,-.01,2.,-25.,.04]])
        self.travel = np.array([[2.5,-1.],[-4.,2.],[0.,0.]])

    def test_centered_projection_matches_inverse_at_current_pixel(self):
        actual,valid = view.project_at(self.m,self.origin,self.travel,0.)
        self.assertTrue(valid.all())
        for j,(m,o,d) in enumerate(zip(self.m,self.origin,self.travel,strict=True)):
            h = geo.projection(m)
            projected = geo.project(h,geo.project(np.linalg.inv(h),o)+d)
            np.testing.assert_allclose(actual[j],projected,atol=1.e-10)
            np.testing.assert_allclose(view.project_at(m,o,d,0.)[0],actual[j],atol=1.e-10)
        np.testing.assert_array_equal(actual[-1],self.origin[-1])

    def test_apparent_size_can_change(self):
        far = np.array([12.,0.,0.,0.,-12.,0.])
        near = 2.*far
        for m,offset in ((near,24.),(far,12.)):
            xy,ok = view.project_at(m,geo.CENTER,np.array([1.,0.]),0.)
            self.assertTrue(ok)
            np.testing.assert_allclose(xy,geo.CENTER+[offset,0.])

    def test_invalid_and_inconsistent_views(self):
        xy,ok = view.project_at(np.zeros_like(self.m),self.origin,self.travel,self.origin)
        self.assertFalse(ok.any())
        np.testing.assert_array_equal(xy,self.origin)
        update,weight = view.blend(self.origin,self.origin+[800.,0.],5.)
        self.assertTrue((weight<.001).all())
        self.assertLess(geo.norm(update-self.origin).max(),.2)

    def test_independent_references_and_causality(self):
        origin = self.origin
        chart = np.repeat(np.eye(3)[None],3,axis=0)
        chart[:,:2,2] = origin-geo.CENTER
        first = geo.CENTER+self.travel*20
        raw = view.transform(chart,first)
        alternate = chart.copy()
        alternate[:,0,2] += 2.
        def infer(n):
            valid = np.array([True,False,True])[:n]
            return view.estimate(raw[:n],geo.CENTER,chart[:n],first[:n],self.travel[:n],
                              self.m[:n],np.full(n,12),origin[:n]+1,valid,alternate[:n],valid)
        all_steps,early = infer(3),infer(2)
        for key in early:
            np.testing.assert_allclose(early[key],all_steps[key][:2])
        for a,r in [('D','B'),('F','B'),('G','A')]:
            np.testing.assert_array_equal(all_steps[a][1],all_steps[r][1])
        np.testing.assert_allclose(all_steps['G'][0],raw[0]+[2.,0.])
        np.testing.assert_allclose(all_steps['D'][-1],origin[-1]+1.)
        np.testing.assert_allclose(all_steps['F'][-1],origin[-1]+[2.,0.])

    def test_oracles_agree_when_both_inputs_are_known(self):
        h = np.stack([geo.projection(100*m) for m in self.m])
        travel = self.travel[:2]
        start = np.array([.015,-.02])
        world = np.vstack([start,start+.05*travel])
        unit = geo.labels(h,world,False)['length_m']
        anchor = geo.project(h[1:],start)
        pred = dict(A_origin=anchor,B=np.zeros_like(anchor))
        result = replay_m5.controls(h,world,travel,self.m[1:]*(100*unit),100*unit,pred)
        for k in ('H','E','E_native'):
            np.testing.assert_allclose(result[k],result['exact'],rtol=0,atol=1.e-9)
        for k in ('E','H'):
            with self.assertRaises(ValueError):
                benchmark_m5.Stream(k)


if __name__=='__main__':
    unittest.main()
