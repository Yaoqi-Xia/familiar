"""CPU-only checks for 007-M4 attribution and disjoint reference categories."""
import json
import unittest

import numpy as np

if __package__:
    from . import diagnose_m as d
else:
    import diagnose_m as d


def example():
    truth = np.tile([100.,100.],(6,1))
    static = truth[1:].copy()
    static[3,0] = 15.
    first = truth[1:].copy()
    first[2,0] = 30.
    outside = np.array([False,True,False,False,True])
    row = dict(n=5,cluster=-1,seed=0,exit=outside,target_in_frame=np.ones(5,bool),
               virtual=truth,static=static)
    m0 = truth.copy()
    m0[1:] += [[48,48],[49,0],[5,0],[7,0],[600,0]]
    valid = dict(initial=[1,1,0,1,0],oracle=[1,1,1,0,0],near=[1,1,1,1,0])
    pred = dict(seed=0,M0=m0,diag_historical_error=np.linalg.norm(first-static,axis=1),
                D_ref=np.array([0,1,1,1,1]),R_ref=np.array([0,1,1,1,1]))
    for k,mask in valid.items():
        e = np.zeros((5,7))
        e[:,6] = mask
        pred['diag_'+k] = e
    for a,dx in dict(B=[-1,-1,0,-1,0],O=[-2,-2,-2,0,0],C=[-1,0,0,0,0],
                     OS=[-2,0,0,0,0],R=[-1,3,-2,0,0],D=[-1,3,-2,0,0]).items():
        pred[a] = m0.copy()
        pred[a][1:,0] += dx
        pred[a+'_accept'] = np.array(dx)!=0
    return row,pred,first


class AttributionTests(unittest.TestCase):
    def test_search_window_and_query_eligibility(self):
        row = d.clip(*example())
        report = d.summarize([row])
        json.dumps(report,allow_nan=False)
        self.assertEqual(report['all']['counts']['template_B'],4)
        self.assertEqual(report['all']['counts']['valid_B'],3)
        self.assertEqual(report['both_valid']['n'],2)
        self.assertEqual(report['B_only']['n'],1)
        self.assertEqual(report['O_only']['n'],1)
        # A diagonal shift (48,48) fits, even though it exceeds 48 px in L2.
        self.assertEqual(report['both_valid_window']['n'],1)
        self.assertEqual(report['both_valid_outside_window']['n'],1)
        self.assertEqual(report['both_valid_exit']['contrasts']['O-B']['delta'],-1.)
        self.assertEqual(report['both_valid_exit']['contrasts']['OS-C']['delta'],0.)
        self.assertEqual(report['strict_both_accept']['n'],1)
        self.assertEqual(report['both_valid_target_offscreen']['n'],0)

    def test_reference_success_breakdown(self):
        data = d.section([d.clip(*example())],'all')['D']
        self.assertEqual(data['first']['n'],1)
        self.assertEqual(data['near_queries'],4)
        self.assertEqual(data['near']['n'],2)
        self.assertEqual(data['near']['improved_n'],1)
        self.assertEqual(data['near']['worsened_n'],1)

    def test_reject_future_reference(self):
        row,pred,first = example()
        pred['R_ref'][2] = 3
        with self.assertRaises(ValueError):
            d.clip(row,pred,first)

    @unittest.skipUnless((d.score.OUT/'pred'/'val'/'group_0000.npz').exists(),
                         'Requires a saved M validation clip')
    def test_saved_validation_clip(self):
        root = d.score.OUT
        with np.load(d.base.paths.path(root/'pred'/'val',0)) as pred, \
                np.load(d.base.paths.path(root/'base'/'val',0)) as raw:
            record = d.clip(d.base.scene('val',0),pred,raw['first'][1:])
        report = d.summarize([record])
        self.assertEqual(report['all']['n'],96)
        self.assertEqual(report['all']['contrasts']['O-B']['steps'],96)


if __name__ == '__main__':
    unittest.main()
