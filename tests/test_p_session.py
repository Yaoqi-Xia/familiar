"""Offline 007-P operator checks. No camera, saved images or model weights."""
import json
from math import pi
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from runtime.main import Session, SpatialSession
from runtime.behavior import Body
from runtime.perspective import DeskCamera
from runtime.shadow_p import Shadow, TURN
from tests.test_n_godot import GODOT, ROOT
from tests.test_o6_camera import K, view
from tests.test_o_session import Desk, Engine


class Player:
    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def forecast(self,rgb,H,position,previous,blocked,quality,sequences):
        assert rgb.shape==(360,640,3) and rgb.dtype==np.uint8 and np.all(rgb==17)
        assert H.shape==(3,3) and quality and sequences.shape==(7,4,3)
        self.calls.append((position.copy(),previous.copy(),blocked))
        pred = np.zeros((7,4,5))
        pred[:,:,:3] = sequences
        pred[:,:,0] = 10.  # Deliberately implausible, must have no movement authority.
        pred[0,3,3] = .9
        return pred


class TestShadow(unittest.TestCase):
    def setUp(self):
        opt = SimpleNamespace(mode='live',radius=6,check_desk=False,grid=False,check_routes=False,
                              view='rgb',hz=5,seconds=60.,perspective=True,check_perspective=False)
        self.space = SpatialSession(opt,Engine())
        self.addCleanup(self.space.close)
        self.player = Player()
        self.s = Session(opt,Desk(),self.space,Shadow(self.player,True))
        self.img = np.full((360,640,3),17,np.uint8)

    def frame(self,t):
        if self.space.pending:
            self.space.pending[0].result(2.)
        return self.s.process(t,self.img,None)

    def place(self,i):
        self.s.event(dict(type='place',id=i,x=319.5,y=179.5))

    def key(self,key):
        self.s.event(dict(type='key',key=key))

    def test_preview_stale_click_and_reset(self):
        self.frame(80.)
        self.frame(81.)
        self.place(1)
        self.frame(81.1)
        self.assertIsNone(self.space.started)
        self.assertFalse(self.player.calls)
        self.assertFalse(self.space.engine.calls)
        self.place(3)
        self.assertEqual(self.space.started,81.1)
        a = self.frame(81.15)
        self.assertEqual(a['phase'],'empty')
        self.assertTrue(a['world']['fresh'])
        self.assertEqual(a['world']['peak'][0],[.9,0.])
        self.assertEqual(a['world']['pred'][0][3],0.)
        self.assertFalse(self.frame(81.2)['world']['fresh'])
        self.assertEqual(len(self.player.calls),1)
        self.key('reset')
        self.place(4)
        self.assertFalse(self.frame(81.5)['placed'])
        self.assertIsNone(self.space.started)
        self.assertEqual(len(self.player.calls),1)

    def test_guided_turns_are_in_place(self):
        self.frame(0.)
        self.place(1)
        self.key('route')
        self.s.event(dict(type='move',dx=0.,dy=1.))
        for i in range(1,101):
            meta = self.frame(i*.2)
            self.assertEqual(meta['motion'],[0.,0.])
            if i in (42,75,99):
                yaw = {42:pi/2,75:-pi/2,99:0.}[i]
                self.assertAlmostEqual(meta['pose3d']['yaw'],yaw)
                self.assertAlmostEqual(pi/2-meta['heading'],yaw)
        for t,phase in [(25,'place'),(35,'hold'),(47,'remove'),(53,'clear'),(60,'end')]:
            meta = self.frame(t)
            self.assertEqual(meta['phase'],phase)
            self.assertEqual('target_xy' in meta,phase in ('place','hold','remove'))
        with TemporaryDirectory() as name:
            folder = Path(name)
            self.s.save(folder,{},None,True)
            scores = json.loads((folder/'results.json').read_text(encoding='utf8'))['evaluation']['world']
            self.assertEqual(scores['max_distance_L'],0.)
            self.assertAlmostEqual(scores['phases']['left']['last_heading_deg'],90.)
            self.assertAlmostEqual(scores['phases']['hold']['forward_peak_contact'],.9)
            self.assertLess(scores['phases']['hold']['turn_mae_deg'],1.e-4)

    def test_backup_keeps_heading_and_reports_executed_motion(self):
        self.s.shadow = Shadow(self.player)
        self.frame(0.)
        self.place(1)
        self.frame(.01)
        self.s.event(dict(type='move',dx=0.,dy=-1.))
        a = self.frame(.21)
        self.assertGreater(a['motion'][1],0.)
        self.assertAlmostEqual(a['world']['prev'][1],-a['motion'][1])
        self.assertAlmostEqual(a['pose3d']['yaw'],0.)
        self.key('turn_left')
        b = self.frame(.41)
        self.assertAlmostEqual(b['world']['prev'][2],TURN)
        self.assertAlmostEqual(b['pose3d']['yaw'],TURN)
        self.assertLess(b['motion'][0],0.)
        self.key('projection')
        self.s.event(dict(type='move',dx=0.,dy=1.))
        c = self.frame(.5)
        self.assertNotIn('pose3d',c)
        self.assertAlmostEqual(pi/2-c['heading'],TURN)
        self.space.map.allow = lambda p,q: False
        self.assertEqual(self.frame(.62)['executed'],[0.,0.])

    def test_weak_tracking_clears_predictions_and_memory(self):
        self.frame(0.)
        self.place(1)
        self.frame(.1)
        count = self.player.resets
        row = dict(t=.22,placed=True,quality='poor',visible=True,spatial={})
        self.s.shadow.metadata(row,self.img,self.s.model.matrix())
        self.assertNotIn('peak',row['world'])
        self.assertEqual(self.player.resets,count+1)
        self.assertEqual(self.frame(.3)['world']['prev'],[0.,0.,0.])


def heading_packets():
    """Calibrated camera orbit and a known script with no learned movement authority."""
    camera,body,shadow = DeskCamera(),Body(),Shadow(Player())
    rgb = np.full((360,640,3),17,np.uint8)
    frames = []
    # Positive left yaw with the fox initially looking towards the viewer.
    script = [('initial',0,0,0,True)]
    script += [('spin',1,0,0,i in (6,24)) for i in range(1,25)]
    script += [('reverse',0,-1,0,True)]
    script += [('walk_turn',-1,1,0,i==6) for i in range(1,7)]
    script += [('orbit',0,0,i,i==360) for i in range(0,361,15)]
    degrees = 0
    for i,(phase,turn,walk,orbit,settle) in enumerate(script):
        t = .2*i
        cv,_,H = view(46,orbit,20.)
        assert camera.observe(t,H,K,cv[:,2])
        degrees += turn*15
        target = np.deg2rad(degrees)
        forward = np.array([np.sin(target),-np.cos(target)])
        if turn:
            shadow.key('turn_left' if turn>0 else 'turn_right')
        shadow.move(0.,walk)
        body.move(*shadow.controls(t,t,'good'))
        old = body.pos.copy()
        def footprint(p):
            pixel = H@np.r_[p,1.]
            return pixel[:2]/pixel[2],24.
        body.tick(.1,'good',footprint)
        delta = body.pos-old
        np.testing.assert_allclose(delta,.08*walk*forward,atol=1.e-8)
        xy,_ = footprint(body.pos)
        pose,metrics = camera.project(t,H,body.pos,xy,24.,'good',delta)
        frame = dict(id=i+1,t=t,mode='demo',motion=body.pos.tolist(),quality='good',placed=True,
                     visible=True,pose3d=pose,perspective=dict(mode='3d',**metrics),spatial=dict(view='rgb'),
                     x=xy[0],y=xy[1],size=24.,speed=body.speed,state=body.action,phase=phase,
                     forward=forward.tolist(),settle=settle)
        shadow.metadata(frame,rgb,H)
        yaw = frame['pose3d']['yaw']
        np.testing.assert_allclose([np.sin(yaw),-np.cos(yaw)],forward,atol=1.e-8)
        assert abs(pi/2-frame['heading']-yaw)<1.e-8
        frames.append(frame)
    return frames


def measure_heading():
    frames = heading_packets()
    with TemporaryDirectory(dir=ROOT/'runs') as tmp:
        packet,report,log = [Path(tmp)/f for f in ('packets.json','poses.json','godot.log')]
        packet.write_text(json.dumps(frames,allow_nan=False),encoding='utf8')
        run = subprocess.run([str(GODOT),'--headless','--path',str(ROOT/'godot'),
                              '--log-file',str(log),'--script',str(ROOT/'tests/p_headless.gd'),
                              '--',str(packet),str(report)],capture_output=True,timeout=15)
        output = log.read_text(encoding='utf8')
        if run.returncode or 'ERROR:' in output:
            raise AssertionError(output)
        samples = json.loads(report.read_text(encoding='utf8'))
    assert len(samples)==len(frames)
    for row,sample in zip(frames,samples):
        sample.update(target_deg=float(np.rad2deg(row['pose3d']['yaw'])),
                      camera_deg=row['perspective']['orbit'],xy_L=row['motion'])
    return dict(frames=len(samples),max_deg_at_200ms=max(v['after_200ms_deg'] for v in samples),
                max_deg_after_1s_hold=max(v['after_hold_deg'] or 0. for v in samples),
                max_deg_on_orbit=max(v['after_200ms_deg'] for v in samples if v['phase']=='orbit'),
                samples=samples)


class TestHeading(unittest.TestCase):
    @unittest.skipUnless(GODOT,'Godot 4 required')
    def test_real_fox_heading(self):
        measurements = measure_heading()
        self.assertLess(measurements['max_deg_on_orbit'],.001)
        self.assertLess(measurements['max_deg_at_200ms'],2.1)
        self.assertLess(measurements['max_deg_after_1s_hold'],.001)
