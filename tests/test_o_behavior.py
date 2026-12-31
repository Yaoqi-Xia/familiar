"""Isolated 007-O movement checks. Obstacles here already include the body margin."""
import unittest

import numpy as np

from runtime.behavior import Body, fits, inside_polygon


def project(point):
    return np.array([320.,180.])+np.asarray(point)*[24.,-24.],24.


def clear_of_circle(center,radius):
    """An independent continuous segment test, including the nearest interior point."""
    def test(start,end):
        step = end-start
        t = max(0.,min(1.,float((center-start)@step)/max(float(step@step),1.e-12)))
        return np.linalg.norm(start+step*t-center)>radius
    return test


def clear_of_box(center,half):
    def test(start,end):
        near,far = 0.,1.
        for origin,direction,h in zip(start-center,end-start,half):
            if abs(direction)<1.e-10:
                if abs(origin)>h:
                    return True
                continue
            a,b = sorted(((-h-origin)/direction,(h-origin)/direction))
            near,far = max(near,a),min(far,b)
        return near>far
    return test


class NavigationTests(unittest.TestCase):
    def test_manual_reports_blocked_intent_and_resumes(self):
        fox = Body()
        fox.move(1.,0.)
        blocked = clear_of_box(np.array([.05,0.]),[.002,1.])
        fox.tick(.1,'good',project,blocked)
        np.testing.assert_allclose(fox.requested,[.08,0.])
        self.assertTrue(fox.contact)
        self.assertEqual(fox.action,'look')
        np.testing.assert_array_equal(fox.pos,[0.,0.])
        fox.tick(.1,'good',project,lambda a,b: True)
        self.assertFalse(fox.contact)
        np.testing.assert_allclose(fox.pos,[.08,0.])
        fox.key('stop')
        fox.tick(.1,'good',project,blocked)
        np.testing.assert_array_equal(fox.requested,[0.,0.])

    def test_round_trip_around_mugs_and_books(self):
        for obstacle in ('mug','book'):
            # Include the entire stress matrix. A wide book near the radial
            # cap can leave too little room on the chosen side for a turn.
            goals = 0
            cases = [(x,y,.95,1.28,1.55) for x in (2.67,3.,3.33) for y in (-.27,0.,.27)]
            for seed in range(32):
                u = np.random.default_rng(seed).uniform
                cases.append((u(2.65,3.35),u(-.29,.29),u(.62,.97),u(.85,1.35),u(.95,1.7)))
            for x,y,r,a,b in cases:
                with self.subTest(obstacle=obstacle,center=(x,y)):
                    center = np.array([x,y])
                    allow = (clear_of_circle(center,r+.65) if obstacle=='mug' else
                             clear_of_box(center,[a+.65,b+.65]))
                    fox = Body()
                    fox.key('route')
                    seen_goal = looked = steered = False
                    for _ in range(450):
                        before = fox.pos.copy()
                        fox.tick(1./15,'good',project,allow)
                        self.assertTrue(allow(before,fox.pos))
                        self.assertLessEqual(np.linalg.norm(fox.pos),6.+1.e-6)
                        self.assertLessEqual(np.linalg.norm(fox.pos-before),1.4/15+1.e-6)
                        self.assertTrue(fits(*project(fox.pos)))
                        if fox.contact:
                            looked |= fox.action=='look' and fox.speed==0.
                            steered |= fox.speed>0. and np.linalg.norm(fox.pos-before-fox.requested)>.001
                        if np.linalg.norm(fox.pos-[6.,0.])<1.e-5:
                            seen_goal = True
                        if fox.plan=='idle':
                            break
                    goals += int(seen_goal)
                    self.assertTrue(looked and steered)
                    self.assertEqual(fox.plan,'idle')
                    self.assertLess(np.linalg.norm(fox.pos),1.e-5)
            self.assertGreaterEqual(goals/len(cases),.85)

    def test_route_does_not_turn_early_at_radius(self):
        fox = Body()
        fox.key('route')
        fox.pos[:] = [4.8,3.6]
        fox.tick(.1,'good',project,lambda a,b: True)
        self.assertEqual(fox.plan,'route')
        self.assertGreater(fox.pos[0],4.8)
        self.assertLess(np.linalg.norm(fox.pos),6.)

    def test_impassable_edge_times_out_and_returns(self):
        fox = Body()
        fox.key('route')
        fox.set_polygon([[-2.,-1.5],[8.,-1.5],[8.,1.5],[-2.,1.5]])
        for _ in range(450):
            fox.tick(.1,'good',project,lambda a,b: max(a[0],b[0])<2.5)
            self.assertLess(fox.pos[0],2.5)
            self.assertTrue(inside_polygon(fox.polygon,fox.pos))
        self.assertEqual(fox.plan,'idle')
        self.assertLess(np.linalg.norm(fox.pos),1.e-5)

    def test_unknown_never_allows_motion_even_when_going_home(self):
        for action in ('auto','home','route'):
            fox = Body()
            fox.pos[:] = [1.,2.]
            fox.key(action)
            for _ in range(450):
                fox.tick(.1,'good',project,lambda a,b: False)
                self.assertEqual(fox.speed,0.)
            np.testing.assert_array_equal(fox.pos,[1.,2.])
            self.assertEqual(fox.plan,'idle')

    def test_auto_and_stop_respect_map_when_detouring(self):
        fox = Body()
        fox.key('auto')
        fox.goal = np.array([5.,0.])
        allow = clear_of_circle(np.array([2.5,0.]),1.4)
        for _ in range(100):
            fox.tick(.1,'good',project,allow)
            if fox.contact and fox.speed>0.:
                break
        self.assertTrue(fox.contact and fox.speed>0.)
        previous = fox.pos.copy()
        fox.key('stop')
        for _ in range(15):
            fox.tick(.1,'good',project,allow)
        np.testing.assert_array_equal(fox.pos,previous)
        self.assertFalse(fox.contact)

    def test_open_floor_matches_legacy_commands(self):
        legacy,spatial = Body(),Body()
        for key in ('route','auto','stop','home'):
            legacy.key(key)
            spatial.key(key)
            for _ in range(300):
                legacy.tick(.1,'good',project)
                spatial.tick(.1,'good',project,lambda a,b: True)
                np.testing.assert_allclose(spatial.pos,legacy.pos,atol=1.e-6)
                self.assertEqual((spatial.plan,spatial.action),(legacy.plan,legacy.action))
