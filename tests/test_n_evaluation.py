"""007-N offline tests. No camera, checkpoint, network or renderer is needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from runtime import evaluation as e


def frame(i,epoch=1,source='grid',motion=0.,mode='live',error=0.):
    x = 320.+24*motion
    return dict(id=i,frame_id=i,t=i/15.,rx=i/15.+.032,fps=60.,placed=True,epoch=epoch,
                visible=True,quality='good',motion=[motion,0.],mode=mode,size=8.,limit=6,
                A=[x+10.,180.],W=[x+3.,180.],D=[x+error,180.],label=[x,180.],
                label_source=source,grid_inv=[[1/24.,0.,0.],[0.,-1/24.,0.],[0.,0.,1.]])


class EvaluationTests(unittest.TestCase):
    def test_empty_and_unplaced(self):
        self.assertEqual(e.evaluate([])['status'],'insufficient')
        unplaced = dict(id=0,epoch=0,t=1.,mode='live',placed=False)
        report = e.evaluate([unplaced])
        self.assertEqual(report['epochs'],{})
        self.assertEqual(report['overall']['frames'],0)
        self.assertIsNone(report['overall']['D']['mean'])
        json.dumps(report,allow_nan=False)

    def test_missing_labels_frame_gaps_and_new_placement(self):
        rows = [frame(0),frame(1,error=1.),dict(frame(2),label=None),frame(3,error=50.),
                frame(5,error=1.),frame(6,error=25.),frame(7,epoch=2,error=0.)]
        result = e.evaluate(rows)
        stats = result['overall']
        self.assertEqual(stats['frames'],5)
        self.assertEqual(stats['id_gaps'],1)
        self.assertEqual(stats['D']['n'],4)
        self.assertEqual(stats['D']['steps'],2)
        self.assertEqual(stats['D']['jumps'],1)
        self.assertEqual(result['epochs']['2']['D']['steps'],0)
        self.assertEqual(stats['coverage'],.8)
        self.assertAlmostEqual(stats['latency_p95_ms'],32.)
        self.assertEqual(result['gates']['jumps']['status'],'insufficient')

    def test_visibility_does_not_censor_predictions(self):
        rows = [frame(0),frame(1,error=5.),dict(frame(2,error=15.),quality='lost',visible=False)]
        overall = e.evaluate(rows)['overall']
        self.assertEqual(overall['availability'],.5)
        self.assertEqual(overall['D']['mean'],10.)
        self.assertEqual(overall['D']['half_l'],.5)
        self.assertEqual(overall['D']['half_l_approx'],0.)

    def test_manual_or_simulated_points_cannot_validate_walk(self):
        for source,mode in [('manual','live'),('sim','live'),('grid','demo'),('grid','replay')]:
            rows = [frame(i,source=source,mode=mode,motion=i/10.) for i in range(61)]
            out = e.evaluate(rows,completed=True,mismatches=0)
            self.assertEqual(out['gates']['r6_mean']['status'],'insufficient')
            self.assertEqual(out['gates']['r6_half_l']['status'],'insufficient')
            self.assertEqual(out['gates']['jumps']['status'],'insufficient')
            if mode!='live':
                self.assertEqual(out['status'],'insufficient')

    def test_round_trip_and_verified_grid_units(self):
        rows = [frame(i,motion=min(i,120-i)/10.,error=6.) for i in range(121)]
        result = e.evaluate(rows,mismatches=0)
        stats = result['overall']
        self.assertEqual(stats['stages']['returns']['frames'],1)
        self.assertEqual(stats['stages']['r6']['D']['steps'],119)
        self.assertEqual(stats['D']['jumps'],0)
        self.assertEqual(stats['D']['half_l'],1.)
        self.assertEqual(stats['D']['half_l_approx'],0.)
        for key in ('returns','r6_mean','r6_p95','r6_half_l','availability','latency','mismatches'):
            self.assertEqual(result['gates'][key]['status'],'pass',key)
        for r in rows:
            r.pop('grid_inv')
        self.assertEqual(e.evaluate(rows)['gates']['r6_half_l']['status'],'insufficient')

    def test_sustained_live_labels_and_jump_windows(self):
        rows = [frame(i) for i in range(1801)]
        ok = e.evaluate(rows)
        self.assertEqual(ok['gates']['jumps']['status'],'pass')
        self.assertEqual(ok['gates']['stationary']['status'],'pass')
        rows[59]['D'][0] += 21.
        bad = e.evaluate(rows)
        self.assertEqual(bad['gates']['jumps']['status'],'fail')
        self.assertEqual(bad['gates']['jumps']['value'],2)
        rows[80]['label'] = None
        self.assertEqual(e.evaluate(rows)['gates']['jumps']['status'],'fail')
        rows[59]['D'][0] -= 21.
        self.assertEqual(e.evaluate(rows)['gates']['jumps']['status'],'insufficient')

    def test_short_run_violation_survives_later_complete_window(self):
        rows = [frame(i) for i in range(1810)]
        rows[2]['D'][0] += 21.
        rows[5]['label'] = None
        for samples in (rows[:4],rows):
            jumps = e.evaluate(samples)['gates']['jumps']
            self.assertEqual(jumps['status'],'fail')
            self.assertEqual(jumps['value'],2)
        self.assertEqual(e.evaluate(rows[:3])['gates']['jumps']['status'],'insufficient')

    def test_delayed_manual_return_does_not_pass_exact_return_gate(self):
        rows = [dict(frame(i,motion=1. if i==1 else 0.),label=None) for i in range(6)]
        rows[4:]=[frame(4,source='manual',error=5.),frame(5,source='manual',error=20.)]
        report = e.evaluate(rows)
        for section in (report['overall'],report['epochs']['1']):
            check = section['stages']['post_return']
            self.assertEqual(check['frames'],1)
            self.assertEqual(check['D']['mean'],5.)
            self.assertAlmostEqual(check['mean_delay_s'],2/15.)
            self.assertEqual(section['stages']['returns']['D']['n'],0)
        self.assertEqual(report['gates']['returns']['status'],'insufficient')

    def test_delayed_return_window_and_interruptions(self):
        def window(samples):
            return e.evaluate(samples)['overall']['stages']['post_return']['frames']
        rows = [dict(frame(i,motion=float(i==1)),label=None) for i in range(154)]
        self.assertEqual(window(rows[:152]+[frame(152,source='manual')]),1)
        self.assertEqual(window(rows[:153]+[frame(153,source='manual')]),0)
        self.assertEqual(window(rows[:3]+[frame(4,source='manual')]),0)
        self.assertEqual(window(rows[:3]+[frame(3,epoch=2,source='manual')]),0)
        self.assertEqual(window(rows[:3]+[dict(frame(3,source='manual'),t=1.)]),0)
        self.assertEqual(window(rows[:3]+[frame(3,source='manual',motion=.5)]),0)
        self.assertEqual(window(rows[:3]+[frame(3,source='grid')]),0)

    def test_nonzero_mismatch_and_no_ack(self):
        out = e.evaluate([dict(frame(i),rx=None) for i in range(35)],mismatches=2)
        self.assertEqual(out['gates']['mismatches']['status'],'fail')
        self.assertEqual(out['gates']['latency']['status'],'insufficient')
        self.assertEqual(out['overall']['ack_missing'],35)
        self.assertEqual(out['overall']['submitted'],35)
        self.assertEqual(out['overall']['skipped'],0)

    def test_skipped_frames_are_not_missing_acknowledgements(self):
        rows = [dict(frame(i),submitted=i>=2) for i in range(40)]
        rows[0].update(rx=None,fps=None)
        rows[1].update(rx=500.,fps=1.)  # Ignore stale renderer fields on an unsent row.
        report = e.evaluate(rows,mismatches=0)
        for stats in (report['overall'],report['epochs']['1']):
            self.assertEqual(stats['submitted'],38)
            self.assertEqual(stats['skipped'],2)
            self.assertEqual(stats['submission_rate'],.95)
            self.assertEqual(stats['ack_count'],38)
            self.assertEqual(stats['ack_missing'],0)
            self.assertEqual(stats['godot_n'],38)
            self.assertAlmostEqual(stats['latency_mean_ms'],32.)
            self.assertEqual(stats['D']['n'],39)
        for key in ('latency','mismatches'):
            self.assertEqual(report['gates'][key]['status'],'pass')

    def test_incomplete_submission_or_ack_blocks_both_passes(self):
        for skipped,missing in [(3,0),(1,1),(40,0)]:
            rows = [dict(frame(i),submitted=i>=skipped) for i in range(40)]
            if missing:
                rows[-1]['rx'] = None
            report = e.evaluate(rows,mismatches=0)
            self.assertEqual(report['overall']['ack_missing'],missing)
            self.assertEqual(report['overall']['skipped'],skipped)
            self.assertEqual(report['overall']['ack_count'],40-skipped-missing)
            for key in ('latency','mismatches'):
                self.assertEqual(report['gates'][key]['status'],'insufficient')

    def test_replay_lengths_are_descriptive_only(self):
        rows = [frame(i,source='sim',mode='replay',motion=i/10.,error=6.) for i in range(61)]
        result = e.evaluate(rows,completed=True,mismatches=0)
        self.assertEqual(result['overall']['D']['half_l'],1.)
        self.assertEqual(result['gates']['r6_half_l']['status'],'insufficient')

    def test_holding_at_radius_is_not_a_continuous_walk(self):
        rows = [frame(0)]+[frame(i,motion=6.) for i in range(1,61)]
        result = e.evaluate(rows,completed=True,mismatches=0)
        self.assertEqual(result['overall']['stages']['hold']['frames'],59)
        self.assertEqual(result['gates']['r6_mean']['status'],'insufficient')
        self.assertEqual(result['gates']['stability']['status'],'insufficient')


class GridTests(unittest.TestCase):
    def test_vector_print_layout(self):
        with TemporaryDirectory() as tmp:
            svg = e.write_board(Path(tmp)/'board.svg').read_text(encoding='utf-8')
        self.assertIn('width="297mm" height="210mm"',svg)
        self.assertEqual(svg.count('translate('),24)

    def test_detector_and_walk_from_off_center_click(self):
        image = np.full((360,640),255,np.uint8)
        for ident,(x,y) in e.MARKERS.items():
            u,v = 320+int(2*x),180-int(2*y)
            if 36<=v<=324:
                image[v-36:v+36,u-36:u+36] = cv2.aruco.generateImageMarker(e._dictionary(),ident,72)
        rgb = np.repeat(image[:,:,None],3,axis=2)
        grid = e.GridEvaluator()
        home = [299.5,159.5]
        for motion in ([0.,0.],[6.,0.],[8.,0.],[0.,-4.]):
            row = grid.update(rgb,home,motion,epoch=1)
            np.testing.assert_allclose(row['label'],home+np.array(motion)*[24.,-24.],atol=.1)
            np.testing.assert_allclose(e._project(row['grid_inv'],row['label']),motion,atol=1.e-5)
        self.assertIsNone(grid.update(np.zeros_like(rgb),home,[0.,0.],1)['label'])
        self.assertIsNotNone(grid.update(rgb,home,[0.,0.],1)['label'])
        self.assertIsNone(grid.update(np.zeros_like(rgb),home,[0.,0.],2)['label'])
        self.assertIsNone(grid.update(rgb,home,[0.,0.],2)['label'])

    def test_initial_scale_frozen_through_camera_motion(self):
        grid = e.GridEvaluator()
        initial = np.array([[2.,0.,319.5],[0.,-2.,179.5],[0.,0.,1.]])
        later = np.array([[1.,0.,209.5],[0.,-1.,139.5],[0.,0.,1.]])
        with patch.object(e,'evaluate_grid',side_effect=[initial,later]):
            grid.update(None,e.CENTER,[0.,0.],1)
            result = grid.update(None,e.CENTER,[6.,0.],1)
        np.testing.assert_allclose(result['label'],[281.5,139.5])


if __name__=='__main__':
    unittest.main()
