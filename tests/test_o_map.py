"""007-O tests using analytic depth. No camera, pretrained model or simulator."""
import unittest

import numpy as np

from runtime.spatial_map import MID, MAX_AGE, SpatialMap


class SpatialMapTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[500.,0,319.5],[0.,500.,179.5],[0,0,1.]])
        self.H = np.array([[24.,0,319.5],[0,-24.,179.5],[0,0,1.]])
        self.depth = np.ones((360,640),np.float32)
        self.m = SpatialMap()

    def observe(self,t=0.,pos=(0.,0.),normal=None):
        return self.m.update(self.depth,self.K,self.H,pos,t,normal)

    def test_flat_and_offscreen(self):
        self.assertTrue(self.observe())
        m = self.m
        np.testing.assert_allclose(m.plane,[0.,0.,-1.,1.],atol=1e-6)
        self.assertAlmostEqual(m.unit,.048)
        self.assertEqual(m.grid.shape,(96,96,6))
        self.assertAlmostEqual(m.grid[MID,MID,4],1.)
        self.assertTrue(m.support.all())
        self.assertTrue(m.allow([0.,0.],[-8.,0.]))
        self.assertFalse(m.allow([0.,0.],[0.,8.]))
        self.assertFalse(m.allow([0.,0.],[500.,0.]))
        self.assertFalse(m.allow([0.,0.],[np.nan,0.]))
        self.assertEqual(m.grid[-1,MID,5],0.)

    def test_tilted_metric_projection(self):
        # Use a true plane with shifted origin and nontrivial camera roll.
        c,s = .8,.6
        u,v = np.array([c,s,0.]),np.array([.8*s,-.8*c,.6])
        origin = np.array([-.08,.02,1.])
        self.H = self.K@np.column_stack((u*.045,v*.045,origin))
        n = np.cross(u,v)
        y,x = np.ogrid[:360,:640]
        rays = n[0]*(x-319.5)/500+n[1]*(y-179.5)/500+n[2]
        self.depth[:] = (n@origin)/rays
        self.assertTrue(self.observe())
        self.assertAlmostEqual(self.m.unit,.045,places=5)
        np.testing.assert_allclose(self.m.plane[:3],n,atol=1.e-6)
        self.assertTrue(self.m.allow([0.,0.],[3.,2.]))
        self.assertLess(np.max(abs(self.m.heights)),1.e-4)

    def test_reject_ambiguous_birth(self):
        self.depth[:,320:] -= .06
        self.assertFalse(self.observe())
        self.assertEqual(self.m.unit,0.)
        self.assertFalse(self.m.walkable.any())
        self.depth[:] = np.nan
        self.assertFalse(self.observe(.2))
        self.depth.fill(1.)
        self.assertTrue(self.observe(.4))

    def test_hole_and_dropoff_block_disconnected_area(self):
        for d in (np.nan,1.2):
            with self.subTest(depth=d):
                self.m.reset()
                self.depth[:,390:415] = d
                self.assertTrue(self.observe())
                self.assertFalse(self.m.allow([0,0],[2.7,0]))
                self.assertTrue(self.m.allow([0,0],[1.7,0]))
                self.assertFalse(self.m.walkable[MID,MID+24])
                self.assertTrue(np.isfinite(self.m.grid).all())

    def test_segment_sweeps_through_obstacle(self):
        self.depth[163:196,385:405] = .952
        self.assertTrue(self.observe())
        m = self.m
        self.assertAlmostEqual(m.grid[MID,MID+12,0],1.,places=4)
        self.assertTrue(m.grid[MID,MID+12,3])
        self.assertTrue(m.walkable[MID,MID+24])
        self.assertFalse(m.allow([0,0],[6,0]))
        self.assertFalse(m.allow([0,.9],[6,.9]))
        self.assertTrue(m.allow([0,2],[6,2]))

    def test_positive_y_and_persistent_occupancy_when_center_moves(self):
        self.depth[117:146,375:408] = .94
        self.assertTrue(self.observe())
        self.assertTrue(self.m.grid[MID+8,MID+12,3])
        self.assertFalse(self.m.grid[MID-8,MID+12,3])
        self.depth.fill(1.)
        self.assertTrue(self.observe(.2,(.95,-.5)))
        np.testing.assert_equal(self.m.center,[1.,-.5])
        self.assertTrue(self.m.grid[MID+10,MID+8,3])
        self.assertTrue(self.observe(.4,(1.,-.5)))
        self.assertFalse(self.m.grid[MID+10,MID+8,3])

    def test_unknown_interruption_is_not_evidence_of_clearance(self):
        self.depth[155:202,370:414] = .95
        self.assertTrue(self.observe())
        for i,d in enumerate((1.,np.nan,1.,1.),1):
            self.depth[155:202,370:414] = d
            self.assertTrue(self.observe(i*.2))
            self.assertEqual(self.m.allow([0,0],[5,0]),i==4)

    def test_normals_block_steep_patch(self):
        normal = np.zeros(self.depth.shape+(3,),np.float32)
        normal[...,2] = -1.
        normal[160:195,380:398] = [1.,0.,0.]
        self.assertTrue(self.observe(normal=normal))
        self.assertFalse(self.m.allow([0,0],[5,0]))
        self.assertFalse(self.m.support[170,390])
        self.assertTrue(self.m.support[170,330])

    def test_no_late_or_stale_map_can_unlock_motion(self):
        self.assertTrue(self.observe(1.))
        self.assertFalse(self.observe(.5))
        self.assertEqual(self.m.stamp,1.)
        self.assertTrue(self.m.expire(1.+MAX_AGE))
        self.assertFalse(self.m.expire(1.1+MAX_AGE))
        self.assertFalse(self.m.allow([0,0],[1,0]))
        self.assertTrue(self.observe(2.))
        self.depth *= 2.
        self.assertFalse(self.observe(2.3))
        self.assertFalse(self.m.valid)
        self.m.reset()
        self.assertTrue(self.observe())
        self.assertAlmostEqual(self.m.unit,.096)

    def test_failed_measurement_locks_immediately(self):
        self.assertTrue(self.observe())
        self.H[:] = 0.
        self.assertFalse(self.observe(.2))
        self.assertFalse(self.m.support.any())
        self.assertFalse(self.m.allow([0,0],[1,0]))
        self.m.reset()
        self.assertFalse(self.m.valid)
