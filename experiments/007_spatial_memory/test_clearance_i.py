"""Independent tests of the virtual route audit, with no model or rendered footage."""

import unittest

import mujoco as mj
import numpy as np

if __package__:
    from . import clearance_i as audit
else:
    import clearance_i as audit


class ClearanceTest(unittest.TestCase):
    def test_camera_area(self):
        # Cross-check using the projected area of a tiny square on the tabletop.
        for tilt in (0., .3, .9):
            axes = audit.sim.g.camera_axes(.48, tilt, -.15)
            eye = np.array([.23, -.11, .75])
            focal = 410.
            length = audit.body_length(eye, axes, focal)
            center = eye - axes[:, 2] * eye[2] / axes[2, 2]
            unit = np.eye(2) * 1.e-6
            world = center[:2] + np.vstack((unit, -unit))
            _, xy, _ = audit.camera_check(world, 0, np.tile(eye, (4, 1)),
                                          np.tile(axes, (4, 1, 1)), focal)
            scale = np.sqrt(abs(np.linalg.det((xy[:2] - xy[2:]) / 2.e-6)))
            self.assertAlmostEqual(length * scale, 24., places=6)

    def test_shape_distance(self):
        for shape, expected in ((mj.mjtGeom.mjGEOM_BOX, 1.),
                                (mj.mjtGeom.mjGEOM_CYLINDER, 2.),
                                (mj.mjtGeom.mjGEOM_CAPSULE, 1.),
                                (mj.mjtGeom.mjGEOM_ELLIPSOID, 1.)):
            size = np.array([1., 2., 3.])
            self.assertAlmostEqual(audit.distance(shape, size, np.array([0., 0., -4.])), expected)
            self.assertEqual(audit.distance(shape, size, np.zeros(3)), 0.)

    def test_distinct_failures(self):
        m = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <geom name="desk" type="box" size=".4 .3 .01" pos="0 0 -.01"/>
              <body mocap="true">
                <geom type="box" size=".01 .01 .05" pos="0 0 .05"/>
              </body>
            </worldbody></mujoco>""")
        d = mj.MjData(m)
        mj.mj_fwdPosition(m, d)
        world = np.array([[0., 0.], [.39, 0.], [0., 0.], [0., 0.], [0., .28]])
        moving = np.array([[.2, 0., 0.], [.2, 0., 0.], [.025, 0., 0.],
                           [0., 0., 0.], [.2, 0., 0.]])
        camera = (np.tile([0., 0., 1.], (5, 1)), np.tile(np.eye(3), (5, 1, 1)), 605.)
        _, masks = audit.check(m, d, world, .05, camera, moving)
        np.testing.assert_array_equal(masks["desk"], [1, 0, 1, 1, 0])
        np.testing.assert_array_equal(masks["ray"], [1, 1, 1, 0, 1])
        np.testing.assert_array_equal(masks["props"], [1, 1, 0, 0, 1])
        np.testing.assert_array_equal(masks["frame"], [1, 1, 1, 1, 0])
        stats = {}
        np.testing.assert_array_equal(audit.record(stats, masks), [1, 0, 0, 0, 0])
        self.assertEqual(stats["failed_combined"], 4)
        self.assertEqual(stats["unsafe_starts"], 0)


if __name__ == "__main__":
    unittest.main()
