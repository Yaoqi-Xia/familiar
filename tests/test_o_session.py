"""Integration checks on synthetic RGB only, including the no-start guarantee."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import unittest
from runtime.geometry import Observation, occluders
from runtime.main import Session, SpatialSession
from tests.test_n_session import FakeEstimator


class Desk(FakeEstimator):
    def matrix(self):
        return np.array([[24.,0,319.5],[0,-24.,179.5],[0.,0.,1.]])


class Engine:
    peak = 12.
    def __init__(self):
        self.calls = []

    def infer(self,rgb):
        self.calls.append(int(rgb[0,0,0]))
        K = np.array([[480.,0.,319.5],[0.,480.,179.5],[0.,0.,1.]])
        normals = np.zeros((360,640,3),np.float32)
        normals[:,:,2] = -1.
        return Observation(np.ones((360,640),np.float32),K,normals,10.)

    def close(self):
        pass


class TestDesk(unittest.TestCase):
    def setUp(self):
        opt = SimpleNamespace(mode='live',radius=6,check_desk=True,grid=False,
                             check_routes=False,view='rgb',hz=5,seconds=100.)
        self.engine = Engine()
        self.space = SpatialSession(opt,self.engine)
        self.addCleanup(self.space.close)
        self.s = Session(opt,Desk(),self.space)
        self.img = np.zeros((360,640,3),np.uint8)

    def place(self,i):
        self.s.event(dict(type='place',id=i,x=319.5,y=179.5))
        self.space.pending[0].result(1.)

    def test_preview_and_clean_input(self):
        for i in range(121):
            self.s.process(i,self.img+i,None)
        self.assertIsNone(self.space.started)
        self.assertIsNone(self.space.pending)
        self.assertEqual(self.engine.calls,[])
        self.place(121)
        self.assertEqual(self.space.started,120)
        meta = self.s.process(120.06,self.img,None)
        self.assertTrue(meta['spatial']['ready'])
        self.assertEqual(self.space.phase,'empty')
        self.assertEqual(self.engine.calls,[120])
        self.assertTrue(meta['placed'])
        self.assertIn('target_xy',meta)
        for view in self.space.views[1:]:
            self.space.key('view')
            self.assertEqual(self.space.view,view)
            result = self.space.display(self.img,meta,self.s.model)
            self.assertEqual(result.shape,(720,1280,3))
        self.assertFalse(self.img.any())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.s.save(folder,{},None,True)
            self.assertEqual(len((folder/'frames.jsonl').read_text(encoding='utf8').splitlines()),1)
            self.assertEqual(json.loads((folder/'results.json').read_text())['summary']['frames'],1)

    def test_stale_completion_does_not_leak_into_new_epoch(self):
        self.s.process(1.,self.img,None)
        self.s.process(1.1,self.img+1,None)
        self.place(1)
        self.place(2)
        m = self.s.process(1.17,self.img+2,None)
        self.assertFalse(m['spatial']['ready'])
        self.assertFalse(m['updated'])
        self.space.pending[0].result(1.)
        self.s.process(1.24,self.img,None)
        self.assertEqual(self.space.source_id,3)
        self.assertEqual(self.engine.calls,[0,2])
        self.s.event(dict(type='key',key='reset'))
        self.assertIsNone(self.space.started)
        self.assertFalse(self.space.map.valid)

    def test_hold_during_stale_frame_or_pan(self):
        self.s.process(1.,self.img,None)
        self.place(1)
        self.s.process(1.07,self.img,None)
        self.assertTrue(self.space.ready)
        self.s.body.key('route')
        row = self.s.process(2.,self.img,None)
        self.assertFalse(row['spatial']['ready'])
        self.assertEqual(row['executed'],[0.,0.])
        self.s.event(dict(type='key',key='stop'))
        self.assertFalse(self.space.auto_trial)

    def test_temporary_loss_revokes_uncommitted_geometry(self):
        self.s.process(1.,self.img,None)
        self.place(1)
        self.space.update(1.06,'poor',self.s.model,self.s.body)
        self.assertFalse(self.space.ready)
        self.assertIsNone(self.space.ref)
        self.assertEqual(self.space.source_id,0)
        self.assertFalse(self.space.map.valid)

    def test_guidance_starts_relative_to_clicked_frame(self):
        self.s.process(110.,self.img,None)
        self.place(1)
        for t,phase in [(110.1,'empty'),(118.2,'add'),(128.2,'hold'),(147.2,'remove'),
                        (158.2,'clear'),(174.2,'book'),(186.2,'uncover'),(196.2,'pan')]:
            self.assertEqual(self.s.process(t,self.img,None)['phase'],phase)
            if self.space.pending:
                self.space.pending[0].result(1.)
        self.assertEqual(self.s.body.plan,'idle')

    def test_occlusion_disabled_after_motion(self):
        self.s.process(1.,self.img,None)
        self.place(1)
        self.s.process(1.06,self.img,None)
        h = self.s.model.matrix()
        obs = self.space.latest
        obs.depth[160:171,315:321] = .8
        heights = (1.-obs.depth)*20.
        args = [obs,heights,self.space.map.plane,self.space.map.unit,h]
        self.assertTrue(occluders(*args,h,[0.,0.],24.))
        other = h.copy()
        other[0,2] += 9
        self.assertFalse(occluders(*args,other,[0.,0.],24.))

    def test_wallet_protocol_records_real_cue(self):
        self.space.flat_object = 'wallet'
        self.s.process(1.,self.img,None)
        self.place(1)
        meta = self.s.process(65.1,self.img,None)
        self.assertEqual(meta['phase'],'wallet')
        self.assertIn('钱包',meta['message'])
        self.assertEqual(self.s.body.plan,'idle')

    def test_gap_protocol_includes_last_frame_and_separate_probes(self):
        self.space.gap_test = True
        self.s.opt.seconds = 60.
        self.s.process(1.,self.img,None)
        self.place(1)
        meta = self.s.process(1.08,self.img,None)
        self.assertEqual(meta['phase'],'edge_start')
        self.assertIn('passage_clear',meta)
        self.assertIn('edge_path_clear',meta)
        for elapsed,phase in [(5.,'wide'),(21.,'narrow'),(37.,'clear_edge'),(46.,'edge'),
                              (59.99,'edge'),(60.,'end'),(60.05,'end')]:
            meta = self.s.process(1.+elapsed,self.img,None)
            self.assertEqual(meta['phase'],phase)
            if phase=='edge':
                self.assertEqual(self.s.body.plan,'route')
            if self.space.pending:
                self.space.pending[0].result(1.)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.s.save(folder,{},None,True)
            saved = json.loads((folder/'results.json').read_text(encoding='utf8'))
            self.assertTrue(saved['summary']['trial_completed'])
