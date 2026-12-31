"""Offline operator flow tests with a fixed projection. No camera access."""
from types import SimpleNamespace
import unittest
import numpy as np

from runtime.main import Session
from runtime.localization import tracking_grade


class FakeEstimator:
    def reset(self,frame,point,t):
        self.texture = 30
        self.click = self.xy = np.array(point)
        self.first = frame[0,0,0]
        self.observed = []
        self.locate([0.,0.])

    def observe(self,frame,t):
        self.observed.append(t)
        return 'good'

    def footprint(self,position):
        return self.xy+np.asarray(position)*[24.,-24.],24.

    def locate(self,position):
        xy,size = self.footprint(position)
        self.latest = dict(quality='good',x=xy[0],y=xy[1],size=size,D=xy.tolist())

    def overlay(self,polygon):
        return []

    def matrix(self):
        return np.eye(3)


class SessionTests(unittest.TestCase):
    def setUp(self):
        opt = SimpleNamespace(mode='live',check_routes=True,seconds=60.,grid=False,radius=6)
        self.session = Session(opt,FakeEstimator())
        self.frame = np.zeros((360,640,3),np.uint8)

    def test_preview_waits_for_click_and_routes_use_placement_time(self):
        session = self.session
        for i in range(100):
            meta = session.process(float(i),self.frame,None)
            self.assertFalse(meta['placed'])
            self.assertIsNone(session.trial_start)
            self.assertEqual(session.trials,0)
        session.event(dict(type='place',id=1,x=1,y=1))
        self.assertIsNone(session.trial_start)
        session.event(dict(type='place',id=100,x=275,y=205))
        self.assertEqual(session.trial_start,99.)
        for i in range(1,901):
            session.process(99+i/15.,self.frame,None)
            if i<45:
                self.assertEqual(session.trials,0)
        self.assertEqual(session.trials,2)
        self.assertEqual(session.rows[100]['D'],[275.,205.])
        for radius in (6,8):
            trace = [r['distance'] for r in session.rows if r.get('limit')==radius]
            self.assertAlmostEqual(max(trace),radius)
            self.assertAlmostEqual(trace[-1],0)

    def test_click_uses_presented_frame_and_check_cannot_move_pet(self):
        s = self.session
        for i in range(5):
            s.process(i/15.,self.frame+i,None)
        s.event(dict(type='place',id=3,x=200,y=180))
        self.assertEqual(s.model.first,2)
        self.assertEqual(s.model.observed,[3/15.,4/15.])
        s.process(5/15.,self.frame,None)
        s.event(dict(type='check',id=6,x=210,y=190))
        self.assertEqual(s.rows[5]['label'],[210.,190.])
        self.assertEqual(s.model.latest['D'],[200.,180.])
        self.assertEqual(s.epoch,1)
        s.event(dict(type='key',key='stop'))
        self.assertIsNone(s.next_route)

    def test_quality(self):
        def grade(x=300.,support=20,age=0.,weak=0.):
            return tracking_grade(support,age,weak,30,(x,180.),True)
        self.assertEqual(grade(),'good')
        self.assertEqual(grade(age=2),'fair')
        self.assertEqual(grade(age=6),'poor')
        self.assertEqual(grade(x=-1),'lost')
        self.assertEqual(grade(support=3,weak=.5),'lost')
