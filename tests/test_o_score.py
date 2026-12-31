"""Numerator and coverage checks for 007-O, independent of benchmark outputs."""
from importlib import import_module
import json
import unittest

score = import_module('experiments.007_spatial_memory.score_o')


def episode(i):
    counts = dict(maps=30,valid=30,usable=30,plane_hit=30,plane_union=30,
                  walk_hit=90,walk_true=100,walk_pred=90)
    arms = {key:dict(counts=counts.copy(),reason={},values=dict(angle=[3.],height=[.08],jitter=[]),
                     hit=False,edge=False,moved=True,collision_frames=0,reached=True,
                     success=True,max_x=6.,detected=None,reopened=None) for key in score.ARMS}
    return dict(index=i,case=score.CASES[i//32],seed=i+907000,steps=150,
                quality={'good':135,'poor':15},forward_ms=[41.],arms=arms)


class ScoreTests(unittest.TestCase):
    def test_refuse_missing_or_duplicate_final_results(self):
        with self.assertRaises(ValueError):
            score.report([episode(0)])
        with self.assertRaises(ValueError):
            score.report([episode(0),episode(0)],partial=True)
        result = score.report([episode(0)],partial=True)
        self.assertEqual(result['status'],'interim')
        self.assertEqual(result['gates']['single_success']['status'],'insufficient')
        self.assertEqual(result['gates']['low_recall']['status'],'insufficient')
        self.assertEqual(result['overall']['tracking_available'],.9)
        json.dumps(result,allow_nan=False)

    def test_denominators_and_event_censoring(self):
        rows = [episode(i) for i in range(256)]
        rows[0]['arms']['O'].update(moved=False,reached=False,success=False)
        rows[0]['arms']['O']['counts'].update(walk_hit=0,walk_true=300,walk_pred=0)
        rows[128]['arms']['O'].update(edge=True,success=False)
        for i in range(160,190):
            rows[i]['arms']['O'].update(detected=0.,reopened=1.)
        result = score.report(rows)
        actual = result['overall']['arms']['O']
        self.assertEqual(actual['routes']['success']['total'],224)
        self.assertEqual(actual['routes']['success']['count'],223)
        self.assertEqual(actual['routes']['edge']['rate'],1/256)
        self.assertEqual(result['paired']['N']['comparison_only'],1)
        self.assertAlmostEqual(actual['metrics']['walk_recall'],255*90/(255*100+300))
        self.assertEqual(actual['detection']['observed_seconds']['p95'],0.)
        self.assertIsNone(actual['detection']['all_scene_p95_seconds'])
        self.assertEqual(result['gates']['detection_deadline_fraction']['status'],'fail')
        self.assertEqual(result['gates']['edge_scene_rate']['status'],'fail')
        json.dumps(result,allow_nan=False)
