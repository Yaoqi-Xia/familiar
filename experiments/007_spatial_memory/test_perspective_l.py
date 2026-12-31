"""Geometry, causality and adapter checks for the frozen 007-L replays."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import perspective_l as run
else:
    import perspective_l as run


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.h3 = np.array([5.,0.,0.,0.,-4.,.01])
        self.K = np.array([[422.,0.,319.5],[0.,422.,179.5],[0.,0.,1.]])
        self.n = np.array([0.,.6,.8])
        self.click = np.array([240., 130.])
        self.cmd = np.array([[.4, .3], [-.2, .3], [.4, .5]])
        self.chart = np.repeat(np.eye(3)[None], len(self.cmd), axis=0)

    def test_axes_from_intrinsics_and_normal(self):
        m = run.from_plane(self.K, self.n, self.h3)
        expected = run.normalize([422.,0.,0.,0.,-.8*422.,.6])
        np.testing.assert_allclose(m, expected, rtol=1.e-12)
        self.assertAlmostEqual(run.geo.center_scale(m),24.)
        self.assertGreater(m[5],0.)
        for q in (0., .3, -.42, .9):
            a, b = np.cos(q), np.sin(q)
            heading = (np.array([[a,b],[-b,a]])@expected.reshape(2,3)).ravel()
            np.testing.assert_allclose(run.from_plane(self.K,self.n,heading*7.),heading,atol=1.e-12)

    def test_exact_independent_reprojection(self):
        for split,i in [('test',51),('unseen',3),('long',1),('fresh',66)]:
            ref = run.reference(split,i)
            with np.load(run.prepare_j.source(split,i)) as z:
                cmd = z['actions'].astype(float)/run.geo.NOMINAL
                truth = run.geo.labels(z['H'], z['world'], False)
                raw, diam = run.geometry(ref['m'],z['xy'][0],cmd,ref['perfect'])
            np.testing.assert_allclose(raw, truth['virtual'], atol=.001, rtol=0)
            np.testing.assert_allclose(diam, truth['virtual_size'], atol=.001,rtol=0)

    def test_guard_and_causality(self):
        for good,n in [(True, -self.n),(False,self.n),(True,np.zeros(3))]:
            self.assertIsNone(run.external(dict(K=self.K,normal=n,ok=good),self.h3))
        m = run.normalize(self.h3)
        raw, size = run.geometry(m, self.click, self.cmd, self.chart)
        p1 = dict(xy=raw+[1.,-1.],raw=raw,size=size,m=m)
        self.assertTrue(run.readout(None, self.click, self.cmd, self.chart,p1)['fallback'])
        changed = self.cmd.copy()
        changed[-1,1] -= 200.
        new = run.from_plane(self.K,self.n,m)
        a = run.readout(new,self.click,self.cmd,self.chart,p1)
        b = run.readout(new,self.click,changed,self.chart,p1)
        self.assertFalse(b['fallback'])
        self.assertEqual(b['invalid'],1)
        np.testing.assert_allclose(a['xy'][:-1],b['xy'][:-1])
        np.testing.assert_allclose(b['xy'][-1],p1['xy'][-1])
        np.testing.assert_allclose(a['xy']-a['raw'],p1['xy']-p1['raw'])

    def test_oracle_isolation(self):
        m = run.normalize(self.h3)
        raw, size = run.geometry(m, self.click, self.cmd, self.chart)
        item = dict(xy=raw,raw=raw,size=size,m=m)
        frozen = self.cmd[None],self.chart[None],[item],[item]
        models = [{arm:dict(K=self.K,normal=self.n,ok=True) for arm in run.MODELS}]
        a,b = {},{}
        with patch.object(run,'controls',return_value=frozen), patch.object(
                run,'diagnostics',return_value=dict(ideal_max=0.)):
            run.routes(None,None,[dict(m=m)],models,[a])
            run.routes(None,None,[dict(m=m*np.array([1,1,1,1,1,.5]))],models,[b])
        self.assertGreater(np.max(np.abs(a['P2']-b['P2'])),.01)
        for arm in ('P0','P1','P3','P4'):
            for suffix in ('','_m','_raw','_size'):
                np.testing.assert_array_equal(a[arm+suffix],b[arm+suffix])


if __name__=='__main__':
    unittest.main()
