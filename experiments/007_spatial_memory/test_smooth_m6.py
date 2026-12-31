"""Causal behavior and reproducibility tests for the multi-reference controller."""
import unittest
import numpy as np

if __package__:
    from . import replay_m6 as replay, smooth_m6 as controller
else:
    import replay_m6 as replay, smooth_m6 as controller


def shift(x=0.,y=0.):
    h = np.eye(3)
    h[:2,2] = x,y
    return h


class SmoothTests(unittest.TestCase):
    def setUp(self):
        self.first = np.array([240.,160.])
        self.filter = controller.Stabilizer()

    def update(self,offset,ok=True):
        return self.filter.step(self.first,self.first,np.eye(3),shift(*offset),ok)

    def test_single_outlier_and_missing_frame(self):
        for ok in (True,False,True,False):
            np.testing.assert_array_equal(self.update([60.,20.],ok),self.first)
            self.assertFalse(self.filter.confirmed)
        self.assertIsNone(self.filter.trusted)

    def test_confirmation_and_rate_cap(self):
        for step in range(25):
            result = self.update([30.,40.])
            self.assertEqual(self.filter.confirmed,step>0)
            np.testing.assert_allclose(result,self.first+[.75*step,1.*step],atol=1.e-8)
        # A large contradictory observation does not dislodge the current memory.
        np.testing.assert_allclose(self.update([-50.,0.]),self.first+[18.75,25.])
        self.assertFalse(self.filter.confirmed)

    def test_persists_and_reprojects_without_current_match(self):
        for _ in range(60):
            self.update([4.,0.])
        # Double the image scale. A 4 px first-view drift now maps to 8 px.
        chart = np.diag([2.,2.,1.])
        for _ in range(70):
            p = self.filter.step(self.first,2*self.first,chart,None,False)
        np.testing.assert_allclose(p,2*self.first+[8.,0.],rtol=0,atol=1.e-4)
        self.assertFalse(self.filter.confirmed)

    def test_no_drag_on_motion(self):
        for _ in range(60):
            self.update([2.,3.])
        far = self.first+np.array([142.,86.])
        p = self.filter.step(far,far,np.eye(3),None,False)
        np.testing.assert_allclose(p,far+[2.,3.],atol=1.e-5)

    def test_guard_and_reset(self):
        self.update([5.,1.])
        self.update([5.,1.])
        p = self.filter.step(self.first,self.first,np.zeros((3,3)),np.eye(3),True)
        self.assertTrue(np.isfinite(p).all())
        self.assertFalse(self.filter.confirmed)
        new = controller.Stabilizer()
        np.testing.assert_array_equal(new.step(self.first,self.first,np.eye(3),None,False),self.first)

    def test_prefix_and_missing_references(self):
        n = 75
        first = self.first+np.cumsum(np.random.default_rng(6).normal(size=(n,2)),axis=0)
        raw = first+[11.,1.]
        chart = np.tile(shift(11.,1.),(n,1,1))
        wide = np.tile(shift(53.,-5.),(n,1,1))
        ok = np.arange(n)%5!=0
        args = first,raw,chart,wide,ok
        full = controller.compare(*args)
        short = controller.compare(*(x[:21] for x in args))
        for k in short:
            np.testing.assert_array_equal(full[k][:21],short[k])
        none = controller.compare(*args[:-1],np.zeros(n,bool))
        for arm in 'BCD':
            np.testing.assert_array_equal(none[arm],raw)
            delta = np.diff(full[arm]-raw,axis=0)
            self.assertLessEqual(replay.geo.norm(delta).max(),controller.MAX_UPDATE+1.e-8)

    @unittest.skipUnless((replay.OLD/'maps/long/group_0041.npz').is_file(),'Requires 007-M5 archive')
    def test_original_long_projection(self):
        for i in (8,18,41):
            with np.load(replay.path(replay.OLD/'maps'/'long',i)) as m, np.load(
                    replay.path(replay.base_m.OUT/'base'/'long',i)) as z:
                commands = np.diff(m['travel'],axis=0,prepend=np.zeros((1,2)))
                first,raw,size = replay.project_route(m['m'][0],float(m['scale']),z['M0'][0],
                                                      commands,z['chart'].astype(float))
                np.testing.assert_allclose(first,z['first'][1:],rtol=0,atol=.005)
                np.testing.assert_allclose(raw,z['M0'][1:],rtol=0,atol=.005)
                np.testing.assert_allclose(size,z['M0_size'],rtol=0,atol=.005)


if __name__=='__main__':
    unittest.main()
