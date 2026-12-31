"""CPU checks for M6 whole-clip selection, per-step masks and route matching."""
import json
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

if __package__:
    from . import score_m6 as m
else:
    import score_m6 as m


def trial(index=0,n=7):
    target = np.tile([100.,100.],(n+1,1))
    target[:,0] += np.arange(n+1)*.5
    valid = np.ones(n,bool)
    p = dict(seed=1234+index,cluster=-1-index,target=target,
             inv=np.tile(np.eye(3),(n+1,1,1)),length_m=2.,
             distance=np.ones(n),safe=valid.copy(),inside=valid.copy(),
             birth_inside=valid.copy(),accept=np.zeros(n,bool),kind='loop')
    for j,a in enumerate(m.ARMS):
        p[a] = target.copy()
        p[a][1:,1] += 1.+j
    return p


class SmoothScoreTests(unittest.TestCase):
    def test_visibility_safe_and_failures(self):
        p = trial()
        p['inside'][-1] = False
        p['safe'][:2] = False
        p['physical'] = np.arange(7)<5
        p['framed'] = np.arange(7)<4
        r = m.summarize([m.measure(p,0)])
        self.assertEqual(r['main']['steps'],7)
        self.assertEqual(r['main']['accepted'],0)
        self.assertEqual(r['main']['A']['mean_l'],.5)
        self.assertEqual(r['main']['A']['half_l'],1.)
        self.assertEqual(r['safe']['steps'],5)
        self.assertEqual(r['physical']['steps'],5)
        self.assertEqual(r['framed']['steps'],4)
        self.assertIsNone(r['inside']['D']['end'])
        self.assertEqual(r['outside']['D']['end'],5.)
        p['birth_inside'][2] = False
        self.assertIsNone(m.measure(p,0))

    def test_displacement_thresholds_and_switch_behavior(self):
        p = trial()
        p['W'][1:,1] = 100.+np.cumsum([5,6,10,11,20,21,0])
        p['accept'] = np.array([1,1,0,0,1,0,0],bool)
        r = m.summarize([m.measure(p,0)])
        main = r['main']['W']
        self.assertEqual(main['jumps5'],5)
        self.assertEqual(main['jumps10'],3)
        self.assertEqual(main['jumps'],1)
        self.assertEqual(main['max_step'],21.)
        self.assertEqual(r['enter']['steps'],2)
        self.assertEqual(r['leave']['steps'],2)
        self.assertEqual(r['switch']['W']['jumps'],1)
        self.assertEqual(r['non_switch']['W']['jumps'],0)

    def test_returns_and_distance_boundaries(self):
        p = trial(n=10)
        p['distance'] = np.array([0,0,1,4.000001,6.,8.,8.1,0.,0.,0.])
        r = m.summarize([m.measure(p,0)])
        self.assertEqual([v['steps'] for v in r['distance'].values()],[5,2,1,1,1])
        self.assertEqual(r['returns']['steps'],1)
        self.assertEqual(r['return_hold']['steps'],3)
        self.assertIsNone(r['returns']['D']['end'])
        self.assertEqual(r['return_hold']['D']['end'],5.)

    def test_durations_and_clusters(self):
        rows = []
        for i,n in enumerate([450,900,1800]):
            p = trial(i,n)
            p['cluster'] = 0 if i<2 else 3
            if i==0:
                p['kind'] = 'sleep'
                p['distance'][:] = 0.
            rows.append(m.measure(p,i))
        out = m.summarize(rows)
        self.assertEqual(out['duration']['30']['sleep']['steps'],450)
        self.assertEqual(out['duration']['120']['moving']['steps'],1800)
        self.assertEqual(out['returns']['steps'],0)
        effect = out['main']['contrasts']['D-A']
        self.assertEqual(effect['clusters'],2)
        self.assertEqual(effect['ci95'],[4.,4.])
        self.assertAlmostEqual(effect['step_px']['delta'],12/3150)
        json.dumps(out,allow_nan=False)

    def test_sparse_ids_five_way_and_core_intersections(self):
        ids = dict(r4=[5,11],r6=[5,17],r8=[5,17],free=[5,17,22],free_visible=[5,22])
        def fake_read(folder):
            return {i:m.measure(trial(i),i) for i in ids[folder.name]},[]
        with mock.patch.object(m,'read',side_effect=fake_read):
            out = m.score(Path('.'),m.ROUTES)
        self.assertEqual(out['paired']['ids'],[5])
        self.assertEqual(out['paired_core']['ids'],[5,17])
        self.assertEqual(out['paired']['free']['main']['clips'],1)
        self.assertEqual(out['paired_core']['free']['main']['clips'],2)
        self.assertEqual(out['free']['main']['clips'],3)
        json.dumps(out,allow_nan=False)

    def test_reject_invalid_predicted_points_and_flags(self):
        for key,i in [('D',0),('W',-1),('accept',1)]:
            p = trial()
            p[key] = p[key].astype(float)
            p[key][i] = np.nan if i==-1 else 42.
            with self.assertRaises(ValueError):
                m.measure(p,0)


if __name__ == '__main__':
    unittest.main()
