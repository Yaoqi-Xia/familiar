"""007-Q capture-time matching and operator checks. No device or visible window."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from runtime.fusion_q import pack
from runtime.main import main, Session, SpatialSession
from runtime.shadow_p import Shadow, TURN
from runtime.world_q import Player, WorldQ
from tests.test_o_session import Desk, Engine


class PlayerSpy:
    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def forecast(self,image,H,pos,previous,blocked,quality,plans):
        assert image.shape==(128,128,10) and image.dtype==np.float16
        assert H.shape==(3,3) and quality and plans.shape==(7,4,3)
        pixel = round((float(image[64,64,0])+1.)*127.5)
        self.calls.append((pixel,H.copy(),pos.copy(),previous.copy(),blocked))
        predicted = np.zeros((7,4,5))
        predicted[:,:,:3] = plans
        predicted[0,:,0] = 50.
        predicted[0,-1,3] = .87
        return predicted


class TestViewerQ(unittest.TestCase):
    def setUp(self):
        options = SimpleNamespace(mode='live',radius=6,check_desk=False,grid=False,
                                  check_routes=False,view='rgb',hz=5,seconds=60.,
                                  perspective=True,check_perspective=False)
        self.engine = Engine()
        self.space = SpatialSession(options,self.engine)
        self.addCleanup(self.space.close)
        self.player = PlayerSpy()
        self.s = Session(options,Desk(),self.space,Shadow(self.player,True,fusion=pack))

    def frame(self,t,color=0):
        if self.space.pending:
            self.space.pending[0].result(5.)
        return self.s.process(t,np.full((360,640,3),color,np.uint8),None)

    def place(self,fid):
        self.s.event(dict(type='place',id=fid,x=319.5,y=179.5))

    def test_preview_and_capture_pairing(self):
        self.frame(0.)
        self.frame(1.,41)
        self.place(1) # stale preview
        self.assertFalse(self.s.placed)
        self.assertIsNone(self.space.started)
        self.assertFalse(self.engine.calls)
        self.assertFalse(self.player.calls)
        self.place(2)
        self.assertEqual(self.space.started,1.)
        self.assertFalse(self.frame(1.1)['world']['show_scores'])
        self.frame(1.2,23)
        self.assertFalse(self.player.calls)
        # Simulate camera motion during inference. The old H and old RGB
        # must go to the forecaster, while the arrows follow the new H.
        captured = self.s.model.matrix()
        moved = captured.copy()
        moved[0,2] += 2.
        self.s.model.matrix = lambda: moved
        meta = self.frame(1.28,74)
        self.assertEqual(self.engine.calls,[41,23])
        self.assertEqual(self.player.calls[0][0],23)
        np.testing.assert_equal(self.player.calls[0][1],captured)
        info = meta['world']
        self.assertTrue(info['show_scores'])
        self.assertEqual(info['source_id'],4)
        self.assertAlmostEqual(info['age'],.08)
        self.assertAlmostEqual(info['arrows'][0][0],moved[0,2])
        held = self.frame(1.31)['world']
        self.assertFalse(held['fresh'])
        self.assertTrue(held['show_scores'])
        self.assertEqual(len(self.player.calls),1)
        self.s.event(dict(type='key',key='reset'))
        self.assertIsNone(self.space.started)
        self.assertFalse(self.frame(1.37)['placed'])
        self.assertIsNone(self.s.shadow.previous)

    def test_pose_is_from_capture_and_bad_alignment_flushes_once(self):
        self.s.shadow = Shadow(self.player,fusion=pack)
        self.frame(0.)
        self.place(1)
        self.frame(.01)
        a = self.frame(.20,7)
        self.s.event(dict(type='key',key='turn_left'))
        b = self.frame(.22,8)
        self.assertNotAlmostEqual(a['world']['theta'],b['world']['theta'])
        self.assertAlmostEqual(self.player.calls[0][2][2],a['world']['theta'])
        self.assertFalse(b['world']['show_scores'])
        self.frame(.4,9)
        c = self.frame(.45,10)
        self.assertTrue(c['world']['show_scores'])
        self.assertAlmostEqual(c['world']['prev'][2],TURN)
        resets = self.player.resets
        chart = self.s.model.matrix()
        self.s.model.matrix = lambda: chart+np.array([[0.,0.,30.],[0.,0.,0.],[0.,0.,0.]])
        self.assertFalse(self.frame(.5)['world']['show_scores'])
        self.assertEqual(self.player.resets,resets+1)
        self.s.model.matrix = lambda: chart
        self.assertFalse(self.frame(.56)['world']['show_scores'])
        self.assertEqual(len(self.player.calls),2)

    def test_no_carry_after_lost_tracking(self):
        self.frame(0.)
        self.place(1)
        self.frame(.2)
        self.frame(.26)
        self.assertEqual(len(self.player.calls),1)
        self.frame(.4)
        self.s.model.observe = lambda frame,t: 'lost'
        lost = self.frame(.44)
        self.assertFalse(lost['world']['show_scores'])
        self.assertIsNone(self.s.shadow.previous)
        self.s.model.observe = lambda frame,t: 'good'
        self.frame(.6)
        self.frame(.7)
        self.assertEqual(len(self.player.calls),2)
        np.testing.assert_equal(self.player.calls[-1][3],np.zeros(3))

    def test_sparse_geometry_does_not_feed_an_impossible_action(self):
        self.frame(0.)
        self.place(1)
        self.frame(.2)
        self.frame(.26)
        resets = self.player.resets
        self.s.shadow.scripted = False
        self.s.shadow.theta += 2*TURN
        self.frame(.4)
        updated = self.frame(.48)
        self.assertTrue(updated['world']['history_skipped'])
        self.assertEqual(self.player.resets,resets+1)
        np.testing.assert_equal(self.player.calls[-1][3],np.zeros(3))

    def test_operator_clock_and_reset_discard_old_epoch(self):
        self.frame(1.)
        self.frame(1.1)
        self.s.event(dict(type='place',id=1,x=319.5,y=179.5),received_at=1.2)
        self.assertAlmostEqual(self.space.started,1.2)
        self.frame(1.2)
        self.frame(1.3)
        self.assertTrue(self.player.calls)
        self.frame(1.4)
        self.s.event(dict(type='key',key='reset'))
        self.assertIsNone(self.space.started)
        self.assertFalse(self.s.placed)
        self.assertIsNone(self.s.shadow.previous)
        with TemporaryDirectory() as tmp:
            self.s.save(Path(tmp),{},None,False)
            self.assertFalse(list(Path(tmp).iterdir()))
        count = len(self.player.calls)
        self.frame(3.)
        self.frame(4.)
        self.assertEqual(len(self.player.calls),count)
        self.s.event(dict(type='place',id=7,x=319.5,y=179.5),received_at=4.1)
        self.frame(4.1)
        self.frame(4.3)
        self.frame(4.4)
        self.frame(63.99)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.s.save(root,{},None,True)
            summary = json.loads((root/'results.json').read_text(encoding='utf8'))['summary']
            self.assertFalse(summary['trial_completed'])
            self.assertAlmostEqual(summary['trial_seconds'],59.89)
            self.assertEqual(summary['frames'],4)
            self.frame(64.1)
            self.s.save(root,{},None,True)
            summary = json.loads((root/'results.json').read_text(encoding='utf8'))['summary']
            self.assertTrue(summary['trial_completed'])
            self.assertEqual(summary['frames'],5)

    def test_cues_and_source_phase_alignment(self):
        self.frame(0.)
        self.place(1)
        for t in [.05,.20,.30,5.95,6.04,24.1,24.2,34.1,34.2,44.1,44.2,52.1,52.2,60.]:
            row = self.frame(t,43)
            self.assertEqual(row['motion'],[0.,0.])
            if t==6.04:
                self.assertEqual(row['phase'],'left')
                self.assertEqual(row['world']['source_phase'],'empty')
            if t==34.2:
                self.assertIn('target_xy',row)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.s.save(root,{},None,True)
            self.assertEqual({f.name for f in root.iterdir()},{'frames.jsonl','results.json'})
            data = json.loads((root/'results.json').read_text(encoding='utf8'))
            self.assertTrue(data['summary']['trial_completed'])
            scores = data['evaluation']['world']
            self.assertEqual(scores['model'],'Q-C')
            self.assertEqual(scores['steps'],scores['unique_sources'])
            self.assertEqual(scores['phases']['hold']['forward_peak_contact'],.87)
            self.assertNotIn('left',scores['phases'])

    def test_cpu_predictor_receives_real_fused_tensor(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'q.pt'
            torch.save(dict(arm='C',state=WorldQ('C').state_dict()),path)
            player = Player(path,'cpu')
        self.s.shadow = Shadow(player,fusion=pack)
        self.frame(0.,72)
        self.place(1)
        self.frame(.2,24)
        result = self.frame(.3,77)
        self.assertTrue(result['world']['fresh'])
        self.assertEqual(np.shape(result['world']['pred']),(7,5))
        self.assertEqual(player.agent.shape,(1,128))

    def test_cli_only_runs_requested_view(self):
        for args in [['--check-world-q'],['--mode','demo','--world-q'],['--world']]:
            with patch('sys.argv',['runtime.main',*args]),patch('runtime.main.run') as run:
                main()
            opt = run.call_args.args[0]
            self.assertTrue(opt.world and opt.perspective and opt.spatial)
            self.assertEqual(opt.world_q,'--world' not in args)
            self.assertEqual(opt.check_world,'--check-world-q' in args)
            if opt.check_world:
                self.assertEqual(opt.seconds,60.)


if __name__=='__main__':
    unittest.main()
