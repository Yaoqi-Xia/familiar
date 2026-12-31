"""Numerical perspective and operator timing checks, without physical input."""
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np

from runtime.main import Session,SpatialSession
from runtime.perspective import DeskCamera, prompt
from tests.test_n_godot import GODOT,ROOT
from tests.test_o_session import Desk,Engine


K = np.array([[400.,0.,319.5],[0.,400.,179.5],[0.,0.,1.]])
POINTS = np.array([[0.,0.,0.],[.5,0.,.7],[0.,.35,.7],[0.,-.3,.15]])


def view(pitch,yaw,z):
    a,b = np.deg2rad([pitch,yaw])
    right = np.array([np.cos(b),np.sin(b),0.])
    forward = np.array([-np.sin(b)*np.cos(a),np.cos(b)*np.cos(a),-np.sin(a)])
    cv = np.stack([right,np.cross(forward,right),forward])
    tr = np.array([1.,.45,z])
    h = K@np.column_stack([cv[:,:2],tr])
    return cv,tr,h/h[2,2]


def project(pose):
    p = np.asarray(pose['foot'])+2*POINTS[:,[0,2,1]]*[1.,1.,-1.]
    cam = (p-pose['eye'])@np.column_stack([pose[k] for k in ('right','up','back')])
    f = 180./np.tan(np.deg2rad(pose['fov'])/2.)
    return cam[:,:2]*[f,-f]/-cam[:,2:]+[319.5,179.5]


class Tests(unittest.TestCase):
    def test_contact_off_axis_varying_angle_scale_and_motion(self):
        c = DeskCamera()
        cv0,_,h0 = view(43.,0.,15.)
        self.assertTrue(c.observe(0.,h0,K,cv0[:,2]))
        xy = np.array([.8,-.7])
        for pitch,yaw,z in [(43.,0.,15.),(43.,0.,7.5),(78.,-33.,10.),(22.,40.,16.)]:
            cv,tr,h = view(pitch,yaw,z)
            pixel = h@np.r_[xy,1.]
            size = np.sqrt(abs(np.linalg.det(h)/pixel[2]**3))
            result,metrics = c.project(.25,h,xy,pixel[:2]/pixel[2],size,'good',[1.,0.])
            truth = ((POINTS+np.r_[xy,0.])@cv.T+tr)@K.T
            np.testing.assert_allclose(project(result),truth[:,:2]/truth[:,2:],atol=1.e-8)
            self.assertAlmostEqual(result['yaw'],np.pi/2)
            self.assertAlmostEqual(metrics['pitch'],pitch)
            self.assertAlmostEqual(metrics['orbit'],yaw)

    def test_lens_order_invalid_tracking_and_recovery(self):
        c = DeskCamera()
        cv,_,h = view(45.,0.,16.)
        args = (h,[0.,0.],[343.,190.],24.)
        self.assertIsNone(c.project(0.,*args,'good'))
        self.assertFalse(c.observe(.1,h,K,[0.,0.,1.]))
        self.assertTrue(c.observe(.2,h,K,cv[:,2]))
        self.assertFalse(c.observe(.15,h,K,cv[:,2]))
        self.assertTrue(c.project(1.1,*args,'good')[1]['tracking_only'])
        self.assertIsNone(c.project(1.2,*args,'poor'))
        self.assertIsNone(c.project(1.25,*args,'fair'))
        self.assertTrue(c.observe(1.3,h,K*1.1,cv[:,2]))
        self.assertEqual(c.lens[0,0],400.)
        self.assertIsNotNone(c.project(1.35,*args,'fair'))
        self.assertIsNone(c.project(1.4,np.zeros((3,3)),*args[1:],'good'))

    def test_only_fresh_strong_adjacent_motion_can_bridge_a_stale_reference(self):
        cv,_,h = view(45.,0.,16.)
        for t,count,age,home,grade,valid in (
                (5.4,30,10.2,[322.,198.],'poor',True),
                (11.1,30,10.2,[322.,198.],'poor',False),
                (4.,30,11.2,[322.,198.],'poor',False),
                (4.,15,7.,[322.,198.],'poor',False),
                (4.,31,7.,[12.,198.],'poor',False),
                (4.,31,7.,[322.,198.],'lost',False)):
            c = DeskCamera()
            self.assertTrue(c.observe(0.,h,K,cv[:,2]))
            pose = c.project(t,h,[0.,0.],home,24.,grade,inliers=count,age=age,home=home)
            self.assertEqual(pose is not None,valid)
            if valid:
                self.assertTrue(pose[1]['bridged'])

    def test_manual_start_replacement_toggle_and_end(self):
        opt = SimpleNamespace(mode='live',radius=6,check_desk=False,grid=False,check_routes=False,
                              view='rgb',hz=5,seconds=60.,perspective=True,check_perspective=True)
        engine = Engine()
        space = SpatialSession(opt,engine)
        self.addCleanup(space.close)
        s = Session(opt,Desk(),space)
        img = np.zeros((360,640,3),np.uint8)
        for i in range(102):
            self.assertNotIn('pose3d',s.process(i,img,None))
        self.assertIsNone(space.started)
        self.assertFalse(engine.calls)
        s.event(dict(type='place',id=102,x=319.5,y=179.5))
        self.assertEqual(space.started,101.)
        space.pending[0].result(2.)
        first = s.process(101.06,img,None)
        self.assertEqual(first['phase'],'still')
        self.assertIn('pose3d',first)
        s.event(dict(type='key',key='projection'))
        s.event(dict(type='key',key='route'))
        s.event(dict(type='move',dx=1.,dy=0.))
        old = s.process(101.12,img,None)
        self.assertNotIn('pose3d',old)
        self.assertEqual(old['perspective']['mode'],'classic')
        self.assertEqual(old['motion'],[0.,0.])
        self.assertEqual((first['x'],first['y']),(old['x'],old['y']))
        s.event(dict(type='key',key='projection'))
        self.assertIn('pose3d',s.process(101.17,img,None))
        s.event(dict(type='key',key='reset'))
        self.assertIsNone(space.started)
        self.assertIsNone(space.camera.axes)
        s.process(120.,img,None)
        s.event(dict(type='place',id=len(s.rows),x=319.5,y=179.5))
        self.assertEqual(space.started,120.)
        space.pending[0].result(2.)
        for t in (0.1,6.,16.,25.,35.,44.,54.,59.99,60.,60.04):
            meta = s.process(120.+t,img,None)
            self.assertEqual(meta['phase'],prompt(t)[0])
            if space.pending:
                space.pending[0].result(2.)
        with TemporaryDirectory() as name:
            path = Path(name)
            s.save(path,{},None,True)
            r = json.loads((path/'results.json').read_text())
            self.assertTrue(r['summary']['trial_completed'])
            self.assertEqual(r['evaluation']['perspective']['frames'],10)

    @unittest.skipUnless(GODOT,'Godot 4 required')
    def test_godot_projection(self):
        with TemporaryDirectory(dir=ROOT/'runs') as name:
            log = Path(name)/'console.log'
            run = subprocess.run([str(GODOT),'--headless','--path',str(ROOT/'godot'),
                                  '--log-file',str(log),'--script',str(ROOT/'tests/o6_headless.gd')],
                                 capture_output=True,timeout=15)
            out = log.read_text(encoding='utf8')
            self.assertEqual(run.returncode,0,out)
            self.assertNotIn('ERROR:',out)
            self.assertIn('007-O6 viewer passed',out)
