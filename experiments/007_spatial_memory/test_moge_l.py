"""007-L tests for frozen MoGe-2 plane extraction and output alignment."""
import unittest
import numpy as np

import moge_l as p


class PlaneTests(unittest.TestCase):
    def test_intrinsics(self):
        normalized = np.array([[.75, 0., .5], [0., 4./3., .5], [0., 0., 1.]])
        pixel = p.intrinsics(normalized, (360,640,3))
        np.testing.assert_allclose(pixel, [[480.,0.,319.5],[0.,480.,179.5],[0.,0.,1.]])

    def test_plane_with_foreground(self):
        normal = np.array([-.08, .54, .84])
        normal /= np.linalg.norm(normal)
        u,v = np.meshgrid((np.arange(640)-319.5)/480., (np.arange(360)-179.5)/480.)
        rays = np.stack([u,v,np.ones_like(u)], axis=-1)
        points = rays / (rays @ normal)[...,None]
        points[55:180,30:290] *= .77
        points[:20] = np.inf
        points[200:220,170:290] = np.nan
        for scale in (.01, 1., 20.):
            result = p.plane(scale*points)
            self.assertTrue(result['ok'])
            self.assertGreater(result['support'], .65)
            np.testing.assert_allclose(result['normal'], normal, atol=1.e-7)

    def test_degenerate(self):
        for value in [np.inf, np.nan, 0., 1.]:
            self.assertFalse(p.plane(np.full((360,640,3), value))['ok'])

    def test_archive_first(self):
        path = p.prepare_j.source('val',0)
        with np.load(path) as f:
            np.testing.assert_array_equal(p.first(path),f['rgb'][0])

    @unittest.skipUnless((p.OUT/'run.json').exists(), 'Requires the five P3 archives')
    def test_first_frame_only(self):
        for split in p.SPLITS:
            with np.load(p.OUT/(split+'.npz')) as result:
                count = p.prepare_j.COUNTS[split]
                self.assertEqual(result['K'].shape,(count,3,3))
                self.assertEqual(result['normal'].shape,(count,3))
                self.assertEqual(result['ok'].dtype,np.bool_)
                np.testing.assert_allclose(np.linalg.norm(result['normal'],axis=1),1.)
                np.testing.assert_allclose(result['K'][:,0,2],319.5)
                np.testing.assert_allclose(result['K'][:,1,2],179.5)
                np.testing.assert_allclose(result['K'][:,0,0],result['K'][:,1,1],rtol=1.e-5)
                for i,key in enumerate(result['rgb_hash']):
                    index = int(np.flatnonzero(result['rgb_hash']==key)[0])
                    np.testing.assert_equal(result['normal'][i],result['normal'][index])


if __name__ == '__main__':
    unittest.main()
