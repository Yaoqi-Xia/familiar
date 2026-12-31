"""CPU-only checks of 007-L units, paired scoring and archived 007-I agreement."""
import json
import unittest

import numpy as np

if __package__:
    from . import score_l as s
else:
    import score_l as s


class ScoringTests(unittest.TestCase):
    def test_simulated_projection_and_norm(self):
        r = s.scene('fresh', 0)
        file = s.paths.path(s.paths.ROOT / 'composite_j' / 'data' / 'fresh', 0)
        with np.load(file) as data:
            center = data['world'][0]
            points = center + r['displacement'] * r['length_m']
            expected = s.geo.project(data['H'][0], points)
            np.testing.assert_allclose(r['static'], expected, atol=1.e-6, rtol=0)
            expected = s.geo.project(data['H'][1:], points+[r['length_m'], 0.])
            pred = np.vstack([r['virtual'][0], expected])
        self.assertAlmostEqual(s.geo.center_scale(r['coeff']), s.geo.DISPLAY)
        got = s.measurement(r, {'P2_raw':pred}, 'P2_raw')
        np.testing.assert_allclose(got['lengths'], 1., atol=1.e-6, rtol=0)

    def test_fails_closed_on_bad_samples(self):
        r = s.scene('val',0)
        for k in (0, -1):
            points = r['virtual'].copy()
            points[k, 0] += 1 if k==0 else np.nan
            with self.assertRaises(ValueError):
                s.measurement(r, {'P1_raw':points}, 'P1_raw')
        with self.assertRaises(ValueError):
            s.measurement(r, {'P1_raw':r['virtual'][:-1]}, 'P1_raw')

    def test_paired_trajectory_weight_and_interval(self):
        rows, left, right = [], [], []
        for i in range(4):
            n = 3 if i==3 else 1
            mask = np.zeros(n, bool)
            row = dict(n=n,cluster=-1 if i==3 else 0,kind='move',paired=np.zeros((2,2)),
                       exit=mask,inside=~mask)
            rows.append(row)
            def item(e):
                return dict(px=np.full(n,e),lengths=np.full(n,e),end=np.array([e,0.]))
            left.append(item(i+1))
            right.append(item(1))
        effect = s.compare(rows,left,right)
        self.assertEqual(effect['clusters'],2)
        self.assertEqual(effect['steps'],6)
        self.assertIsNone(effect['exit'])
        self.assertEqual(effect['delta'],2.)
        self.assertEqual(effect['ci95'],[1.,3.])
        self.assertAlmostEqual(effect['matched']['delta'],4./3)
        with self.assertRaises(ValueError):
            s.matched(rows[:2],left[:2])

    def test_long_and_matched_cluster_counts(self):
        for split, expected in [('long',48), ('test',240)]:
            rows = [s.scene(split,i) for i in range(s.COUNTS[split])]
            items = [dict(px=np.ones(r['n']), lengths=np.zeros(r['n']),
                          end=r['paired'][-1] if 'paired' in r else None) for r in rows]
            report = s.compare(rows,items,items)
            self.assertEqual(report['clusters'],expected)
            self.assertEqual(report['ci95'],[0.,0.])
            if split=='long':
                self.assertEqual(report['steps'],50400)
                self.assertEqual(report['sleep120']['clusters'],6)
                self.assertNotIn('matched',report)
            else:
                self.assertEqual(report['steps'],24576)
                self.assertEqual(report['matched']['clusters'],8)
                self.assertEqual(report['matched_miss']['steps'],8)

    @unittest.skipUnless((s.score_i.OUT/'results.json').exists(), 'Requires 007-I archives')
    def test_full_test_split_agrees_with_i4(self):
        old = json.loads((s.score_i.OUT/'results.json').read_text(encoding='utf-8'))
        ref = old['runs']['70801']['test']['H3']['I4']
        rows, items = [], []
        for i in range(s.COUNTS['test']):
            row = s.scene('test',i)
            rows.append(row)
            with np.load(s.paths.path(s.score_i.OUT/'pred'/'test',i)) as record:
                pred = dict(P1=record['H3_I4'], P1_size=record['H3_size'], P1_m=row['coeff'])
                if row['cluster']>=0:
                    pred['P1_paired'] = record['H3_paired']
                items.append(s.measurement(row,pred,'P1'))
        report = s.summarize(rows,items)
        json.dumps(report, allow_nan=False)
        for key in ('steps','mean','p95','median','mean_l','exit','exit_n','exit_l','exit_half',
                    'half_l','loop_end','step_px','feasible','feasible_steps','feasible_exit',
                    'clean_clips','size_mape','size_p95','size_ok'):
            self.assertAlmostEqual(report[key],ref[key],msg=key)
        self.assertEqual(report['by_net_distance_l'],ref['by_net_distance_l'])
        # 007-I computed pairwise distances directly in the saved float32 dtype.
        self.assertAlmostEqual(report['matched'],ref['matched']['spread'], places=5)
        self.assertAlmostEqual(report['matched_miss'],ref['matched']['miss'], places=5)
        self.assertAlmostEqual(report['feasible_matched'],ref['matched']['feasible_spread'], places=5)


if __name__ == '__main__':
    unittest.main()
