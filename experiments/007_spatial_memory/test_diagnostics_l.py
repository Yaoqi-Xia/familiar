"""CPU checks of camera clusters and common-sample controls in 007-L."""
import json
import unittest

import numpy as np

if __package__:
    from . import diagnostics_l as d
else:
    import diagnostics_l as d


def fixture(i):
    """Use a two-step track with known mean errors."""
    truth = np.array([[1.,1.],[1.,2.],[2.,2.]])
    offset = np.array([[0.,0.],[1.,0.],[1.,0.]])
    r = dict(seed=i,cluster=-1-i,virtual=truth,n=2,exit=np.array([False,True]))
    pred = dict(seed=i,rgb_hash=str(i),P1=truth+offset*(i+1),P1_raw=truth+offset,
                P2=truth,P2_raw=truth,diag_ideal_max=0.,diag_shape=np.full(2,2.),
                diag_shape_raw=np.ones(2),diag_p1_perfect_chart=np.ones(2),
                diag_shape_perfect_chart=np.ones(2),diag_p2_perfect_chart=np.zeros(2))
    for arm in d.MODELS:
        prefix = 'diag_'+arm+'_'
        pred[arm] = truth+offset*2
        pred[arm+'_raw'] = pred[arm]
        pred[arm+'_fallback'] = False
        pred[arm+'_invalid'] = 0
        pred[prefix+'normal_deg'] = 2.+i
        pred[prefix+'focal_ape'] = .1
        pred[prefix+'focal_ratio'] = .9
        for k in d.CONTROL:
            pred[prefix+k] = np.full(2,3.+i)
    return r,pred


class DiagnosticTests(unittest.TestCase):
    def test_common_subset_and_exclusions(self):
        clips = [fixture(i) for i in range(5)]
        invalid = clips[1][1]
        for key in list(invalid):
            if key.startswith('diag_P4_'):
                del invalid[key]
        invalid.update(P4_fallback=True,P4=invalid['P1'],P4_raw=invalid['P1_raw'])
        clips[2][1]['P4_invalid'] = 1
        clips[3][1].update(diag_P4_known_f_fallback=True,diag_P4_known_f_invalid=0)
        clips[4][1].update(diag_P4_known_n_fallback=False,diag_P4_known_n_invalid=1)
        result = d.summarize([d.read_clip(*clip) for clip in clips])
        json.dumps(result,allow_nan=False)
        model = result['P4']
        self.assertEqual(model['model_ok'],4)
        self.assertEqual(model['fallback_steps'],3)
        self.assertEqual(model['invalid_clips'],1)
        self.assertEqual(model['primary_used'],3)
        self.assertEqual(model['control_excluded'],2)
        self.assertEqual(model['used'],1)
        self.assertEqual(model['control_flags']['known_f']['reported'],1)
        self.assertEqual(model['control_flags']['known_n']['invalid_steps'],1)
        self.assertEqual(model['errors']['P1']['mean'],1.)
        self.assertEqual(model['errors']['P4']['mean'],2.)
        self.assertEqual(model['errors']['known_f']['mean'],3.)
        self.assertEqual(model['normal_deg']['mean'],2.)
        self.assertEqual(result['P3']['used'],5)
        self.assertEqual(result['P3']['control_flags']['known_f']['reported'],0)
        self.assertEqual(result['errors']['P1']['mean'],3.)
        self.assertEqual(result['contrasts']['shape-P1']['delta'],-1.)

    def test_no_usable_estimate(self):
        r,p = fixture(0)
        p['P3_invalid'] = 1
        stats = d.external([d.read_clip(r,p)],'P3')
        self.assertEqual(stats['errors'],{})
        self.assertIsNone(stats['normal_deg'])

    def test_reject_incomplete_trajectory_or_flags(self):
        for key,value in [('diag_shape',np.ones(1)),('diag_shape',np.array([1.,np.nan])),
                          ('diag_P4_known_f_invalid',1),('P3_fallback',True)]:
            r,p = fixture(0)
            p[key] = value
            with self.assertRaises((ValueError,AssertionError)):
                d.read_clip(r,p)

    @unittest.skipUnless((d.s.OUT/'pred'/'val.json').exists(),'Requires 007-L validation replay')
    def test_validation_clusters(self):
        out = d.run(d.s.OUT/'pred',('val',))['val']
        self.assertEqual(out['steps'],12288)
        self.assertEqual(out['clusters'],120)
        self.assertEqual(out['contrasts']['shape_raw-P1_raw']['clusters'],120)
        self.assertLess(out['ideal_max'],.005)
        for arm in d.MODELS:
            self.assertEqual(out[arm]['paired']['clips'],12)
            self.assertLessEqual(out[arm]['used'],out[arm]['model_ok'])


if __name__ == '__main__':
    unittest.main()
