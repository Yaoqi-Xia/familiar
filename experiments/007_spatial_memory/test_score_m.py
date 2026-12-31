"""Small CPU-only checks for the 007-M scorer."""
import json
import unittest

import numpy as np

if __package__:
    from . import score_m as m
else:
    import score_m as m


def trial():
    truth = np.array([[30.,30.],[60.,30.],[90.,30.],[120.,30.]])
    outside = np.array([False,False,True])
    r = dict(n=3,cluster=-1,kind='move',virtual=truth,length_m=1.,
             inv=np.tile(np.eye(3),(4,1,1)),exit=outside,inside=~outside,
             target_in_frame=np.ones(3,bool),safe=np.array([True,False,True]),
             distance=np.array([1.,2.,3.]),displacement=np.array([[1.,0.],[2.,0.],[3.,0.]]))
    pred = dict(M0=truth.copy(),B=truth.copy(),B_accept=np.array([True,True,False]))
    pred['M0'][1:,0]+=2.
    pred['B'][1:,0]+=[1.,21.,0.]
    return r,pred


class MatchingTests(unittest.TestCase):
    def test_scores_count_steps_and_acceptance(self):
        r,p = trial()
        a,b = m.measure(r,p,'B'),m.measure(r,p,'M0')
        out = m.summarize([r],[a],[b])
        self.assertEqual(out['steps'],3)
        self.assertEqual(out['accept_n'],2)
        self.assertEqual(out['improved_n'],1)
        self.assertEqual(out['worsened_n'],1)
        self.assertEqual(out['accepted_mean'],11.)
        self.assertEqual(out['jumps'],1)
        self.assertEqual(out['jumps_at_accept'],0)
        self.assertEqual(out['step_p95'],np.percentile([1,20,21],95))
        self.assertEqual(out['feasible'],.5)
        self.assertEqual(out['infeasible'],21.)
        self.assertAlmostEqual(out['relative_pct'],100*(22/6-1))
        effect = m.contrast([r],[a],[b])
        self.assertAlmostEqual(effect['relative_pct'],out['relative_pct'])
        self.assertAlmostEqual(effect['jumps_rate']['delta'],1/3)
        self.assertEqual(effect['exit']['delta'],-2.)
        json.dumps((out,effect),allow_nan=False)

    def test_archived_replay_and_mask_checks(self):
        r,p = trial()
        for mask in (np.ones(2,bool),np.ones(3,dtype=float)):
            with self.assertRaises(ValueError):
                m.measure(r,dict(p,B_accept=mask),'B')
        archive = dict(P1_raw=p['M0'].copy())
        self.assertEqual(m.replay_error(p,archive,False),{'M0':0.})
        archive['P1_raw'][-1,0] += .01
        with self.assertRaises(ValueError):
            m.replay_error(p,archive,False)

    def test_adjusted_click_is_scored_separately(self):
        rows,items = [],[]
        for j in range(3):
            r,p = trial()
            target = r['virtual'].copy()
            target[0,1] += 10+j
            r.update(cluster=0,paired=target,paired_ok=True)
            p['B_paired'] = target.copy()
            p['B_paired'][-1,0] += j
            p['M0_paired'] = target.copy()
            previous = dict(P1_raw=p['M0'],P1_raw_paired=target)
            self.assertEqual(m.replay_error(p,previous,True)['M0_paired'],0.)
            items.append(m.measure(r,p,'B'))
            rows.append(r)
        out = m.summarize(rows,items,items)
        self.assertAlmostEqual(out['matched'],4/3)
        self.assertAlmostEqual(out['mean'],22/3)
        self.assertEqual(out['clusters'],1)
        with self.assertRaises(ValueError):
            m.measure(rows[-1],dict(p,B_paired=p['B']),'B')

    def test_three_sleep_durations(self):
        rows,stream = [],[]
        for i in range(18):
            n = (450,900,1800)[i//6]
            outside = np.zeros(n,bool)
            rows.append(dict(seed=i,n=n,kind='sleep',distance=np.zeros(n),cluster=-1-i,
                             exit=outside,inside=~outside))
            stream.append(dict(px=np.full(n,i//6,dtype=float),lengths=np.ones(n),
                               step=np.zeros(n),jump=np.zeros(n),accept=outside))
        sleep,effects = m.sleep_scores(rows,dict(M0=stream,C=stream))
        self.assertEqual(sleep['M0']['steps'],18900)
        self.assertEqual(sleep['C']['end'],1.)
        self.assertAlmostEqual(sleep['M0']['mean'],10/7)
        self.assertEqual(sleep['C']['duration']['120']['end'],2.)
        self.assertEqual(effects['C-M0']['sleep120']['clusters'],6)
        self.assertEqual(len(sleep['C']['per_clip']),18)
        json.dumps((sleep,effects),allow_nan=False)

    @unittest.skipUnless((m.base.OUT/'pred'/'val.json').exists(),'Requires 007-L validation replay')
    def test_one_archived_clip(self):
        row = m.base.scene('val',0)
        with np.load(m.base.paths.path(m.base.OUT/'pred'/'val',0)) as old:
            p = dict(M0=old['P1_raw'])
            m.replay_error(p,old,False)
            a = m.measure(row,p,'M0')
            ref = m.base.measurement(row,old,'P1_raw')
            np.testing.assert_array_equal(a['px'],ref['px'])
            np.testing.assert_array_equal(a['lengths'],ref['lengths'])


if __name__ == '__main__':
    unittest.main()
