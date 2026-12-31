"""007-Q sensor registration, geometry failure and feature budget checks."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from runtime.fusion_q import ACTIVE, SHAPE, pack


prepare = import_module('experiments.007_spatial_memory.prepare_q')
augment = import_module('experiments.007_spatial_memory.augment_q')


def plane(tilt=35., azimuth=20., scale=1.):
    a, b = np.deg2rad([tilt, azimuth])
    right = np.array([np.cos(b), np.sin(b), 0.])
    forward = np.array([-np.sin(b)*np.sin(a), np.cos(b)*np.sin(a), -np.cos(a)])
    rot = np.stack([right, np.cross(forward, right), forward])
    trans = np.array([.4, -.8, 18.])
    K = np.array([[450.,0.,319.5],[0.,450.,179.5],[0.,0.,1.]])
    H = K @ np.column_stack((rot[:,:2], trans))
    y, x = np.indices((360,640))
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(K).T
    n = rot[:,2]
    z = (n @ trans) / (rays @ n)
    depth = np.float32(z * scale)
    obs = SimpleNamespace(depth=depth,K=K,normal=np.broadcast_to(n.astype('f'), rays.shape).copy())
    pts = (rays * z[...,None] - trans) @ rot
    return obs, H, pts


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((360,640,3),np.uint8)
        self.rgb[:5, :5] = [255,0,0]
        self.rgb[-5:, -5:] = [0,255,0]

    def test_pixel_registration_and_fixed_world_axes(self):
        for tilt,yaw,scale in [(0.,0.,1.), (47.,-64.,.048), (23.,89.,.11)]:
            obs,H,points = plane(tilt,yaw,scale)
            frame = pack(self.rgb, obs, H)
            self.assertEqual(frame.shape,SHAPE)
            self.assertEqual(frame.dtype,np.float16)
            self.assertFalse(frame[:28].any())
            self.assertFalse(frame[100:].any())
            region = frame[ACTIVE]
            np.testing.assert_array_equal(region[0,0,:3],[1,-1,-1])
            np.testing.assert_array_equal(region[-1,-1,:3],[-1,1,-1])
            self.assertTrue(region[...,9].all())
            np.testing.assert_allclose(region[...,3:6],points[2::5,2::5],atol=.02)
            np.testing.assert_allclose(region[...,6:8],0.,atol=1.e-4)
            np.testing.assert_allclose(region[...,8],1.,atol=1.e-4)

    def test_height_does_not_flatten_to_desk(self):
        obs,H,_ = plane(0.,0.,.06)
        obs.depth[42,42] = 17.*.06
        obs.normal[42,42] = [1.,0.,0.]
        sample = pack(self.rgb,obs,H)[ACTIVE][8,8]
        np.testing.assert_allclose(sample[5:],[1.,1.,0.,0.,1.],atol=1.e-3)

    def test_missing_geometry_retains_color(self):
        obs,H,_ = plane()
        base = pack(self.rgb,None,H)
        obs.depth[:] = np.nan
        self.assertFalse(base[...,3:].any())
        np.testing.assert_array_equal(pack(self.rgb,obs,H),base)
        obs,H,_ = plane()
        np.testing.assert_array_equal(pack(self.rgb,obs,H*0),base)
        obs.depth[2,2] = np.nan
        obs.normal[-3,-3] = np.inf
        filled = pack(self.rgb,obs,H)
        self.assertTrue(np.isfinite(filled).all())
        self.assertFalse(filled[28,0,3:].any())
        self.assertFalse(filled[99,-1,3:].any())
        self.assertTrue(filled[42,1,9])
        np.testing.assert_array_equal(filled[..., :3],base[..., :3])

    def test_only_sensor_and_chart_with_storage_limit(self):
        obs,H,_ = plane()
        engine = Mock()
        engine.infer.return_value = obs
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            src = Path(tmp)/'sensor.npz'
            dest = src.with_suffix('.npy')
            np.savez(src, rgb=self.rgb[None], H=H[None])
            with self.assertRaisesRegex(RuntimeError,'capped'):
                prepare.process(engine,pool,src,dest,100)
            self.assertFalse(dest.exists())
            engine.infer.assert_not_called()
            for _ in range(2):
                self.assertEqual(prepare.process(engine,pool,src,dest,2**20),[1.])
            self.assertEqual(engine.infer.call_count,1)
            self.assertEqual(np.load(dest).shape,(1,*SHAPE))


class AugmentationTests(unittest.TestCase):
    def test_static_only_and_replay(self):
        bounds = np.array([-8.,8.,-6.,6.])
        prop = augment.Prop(3.,0.,.65,.65,1.,True)
        for index in (6,7):
            self.assertFalse(list(augment.samples(index,bounds,[prop])))
        seen = []
        for kind,(pos,commands,outcomes) in augment.samples(1,bounds,[prop]):
            seen.append(kind)
            self.assertEqual(pos.shape,(49,3))
            self.assertLessEqual(np.linalg.norm(commands[:,:2],axis=-1).max(),.250001)
            self.assertLessEqual(abs(commands[:,2]).max(),augment.TURN)
            for i,cmd in enumerate(commands):
                state,effect = augment.transition(pos[i],cmd,bounds,[prop])
                np.testing.assert_allclose(state,pos[i+1],atol=1.e-7)
                np.testing.assert_allclose(effect,outcomes[i],atol=1.e-7)
            if kind=='detour':
                self.assertFalse(outcomes[:,3:].any())
                self.assertGreater(pos[:,0].max(),4.)
                self.assertGreater(abs(pos[:,1]).max(),1.)
            else:
                self.assertGreater(outcomes[:,3].sum(),1)
        self.assertEqual(seen,['approach','detour','detour'])

    def test_rotations_and_edges(self):
        bounds = np.array([-8.,8.,-6.,2.])
        _,(pos,a,y) = next(augment.samples(0,bounds,[]))
        self.assertFalse(y[:,3:].any())
        self.assertGreater(abs(a[:,2]).sum(),np.pi)
        _,(pos,a,y) = next(augment.samples(5,bounds,[]))
        self.assertTrue(y[:,4].any())
        self.assertLessEqual(pos[:,1].max(),1.5)


if __name__=='__main__':
    unittest.main()
