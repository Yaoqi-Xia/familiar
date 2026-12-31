"""CPU checks of M5 cohort assignment, error units and paired resampling."""
import json
import unittest

import numpy as np

if __package__:
    from . import score_m5 as m
else:
    import score_m5 as m


def example(seed=0, n=4):
    poses = np.tile([100.,100.],(n+1,1))
    poses[:,0] += np.arange(n+1)*3.
    row = dict(seed=seed,n=n,cluster=-1-seed,kind='visible',virtual=poses,
               inv=np.tile(np.eye(3),(n+1,1,1)),length_m=2.,distance=np.linspace(0.,4.,n),
               safe=np.ones(n,bool),inside=np.ones(n,bool),target_in_frame=np.ones(n,bool))
    predictions = {a:poses.copy() for a in m.ARMS}
    for j,a in enumerate(m.ARMS):
        predictions[a][1:,0] += j+1.
    predictions['seed'] = seed
    return row,predictions,dict(seed=seed,M0=predictions['A'].copy())


class ViewTests(unittest.TestCase):
    def test_whole_clip_cohorts(self):
        r,_,_ = example()
        r['distance'][1] = 4.000009
        self.assertEqual(m.cohorts(r),(True,True))
        r['distance'][1] = 4.000011
        self.assertEqual(m.cohorts(r),(True,False))
        r['distance'][1] = 2.
        r['target_in_frame'][2] = False
        self.assertEqual(m.cohorts(r),(True,False))
        r['inside'][1] = False
        self.assertEqual(m.cohorts(r),(False,False))

    def test_step_motion_and_feasible_ends(self):
        r,p,old = example()
        r['safe'][-1] = False
        p['B'][1:,1] += [0.,20.,-1.,0.]
        a = m.measure(r,p,old)
        b = m.measure(*example(1))
        b['main'] = b['product'] = False
        out = m.summarize([a,b])
        json.dumps(out,allow_nan=False)
        self.assertEqual(out['all']['steps'],8)
        self.assertEqual(out['leaves']['steps'],4)
        self.assertEqual(out['product']['steps'],4)
        main = out['main']
        self.assertEqual(main['B']['jumps'],1)
        self.assertEqual(main['A']['step_px'],.25)
        self.assertEqual(main['A']['mean_l'],.5)
        self.assertEqual(main['A']['half_l'],1.)
        self.assertEqual(main['A']['end'],1.)
        self.assertEqual(main['feasible']['steps'],3)
        self.assertIsNone(main['feasible']['A']['end'])
        self.assertEqual(main['clean']['clips'],0)
        self.assertIsNone(main['clean']['contrasts']['F-D'])
        self.assertEqual(sum(v['steps'] for v in main['by_net_distance_l'].values()),4)
        self.assertEqual(main['contrasts']['F-D']['delta'],2.)

    def test_bootstrap_matches_007_h(self):
        rows = []
        for i,cluster in enumerate([4,-1,4,4,-5,-9]):
            r,p,old = example(i,2+i)
            r['cluster'] = cluster
            p['D'][1:,0] += .1*i
            rows.append(m.measure(r,p,old))
        summary = m.summarize(rows)['main']
        self.assertEqual(summary['clusters'],4)
        self.assertEqual(summary['clips'],6)
        for col,k in [('px',None),('step','step_px'),('units','mean_l')]:
            expected = m.base.h.paired(rows,[r[col][:,5] for r in rows],[r[col][:,3] for r in rows])
            effect = summary['contrasts']['F-D']
            if k:
                effect = effect[k]
            self.assertAlmostEqual(effect['delta'],expected['delta'])
            np.testing.assert_allclose(effect['ci95'],expected['ci95'],rtol=0.,atol=1.e-10)

    def test_bad_seed_replay_and_click(self):
        r,p,old = example()
        for key in ('A','G','seed'):
            modified = {k:np.array(v).copy() for k,v in p.items()}
            modified[key].flat[3 if key=='A' else 0] += 1
            with self.assertRaises(ValueError):
                m.measure(r,modified,old)

    def test_sleep_and_moving(self):
        r,p,old = example(n=450)
        r['kind'] = 'sleep'
        a = m.measure(r,p,old)
        b = m.measure(*example(1,n=900))
        out = m.summarize([a,b])['main']
        self.assertEqual(out['duration']['30']['sleep']['steps'],450)
        self.assertEqual(out['duration']['60']['moving']['steps'],900)
        self.assertEqual(out['sleep']['steps']+out['moving']['steps'],out['steps'])

    @unittest.skipUnless((m.OLD/'val'/'group_0000.npz').is_file(),'Requires 007-M validation data')
    def test_one_saved_clip(self):
        row = m.base.scene('val',0)
        with np.load(m.base.paths.path(m.OLD/'val',0)) as old:
            pred = {a:old['M0'] for a in m.ARMS}
            pred['seed'] = old['seed']
            data = m.measure(row,pred,old)
            ref = m.base.measurement(dict(row,cluster=-1),dict(A_raw=old['M0']),'A_raw')
        for key,new in [('px','px'),('step','step'),('lengths','units')]:
            np.testing.assert_allclose(data[new][:,0],ref[key],atol=1.e-9,rtol=0.)


if __name__ == '__main__':
    unittest.main()
