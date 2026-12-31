"""Independent checks for geometry, runtime causality, removals and training boundaries."""
import json
import unittest

import numpy as np
import torch
import agent_h
import body_f
import control_h
import data_h
import infer_h
import runtime_h
import tracks_h as paths
import vision_g

OUT=paths.OUT


class Geometry(unittest.TestCase):
    def test_inverse(self):
        m=torch.tensor([[5.,.2,.0002,-.05,-4.,.005],[4.,-.5,-.0004,.15,-3.2,.006]])
        p=torch.tensor([[71.,202.],[567.,63.]])
        torch.testing.assert_close(agent_h.project(agent_h.local_position(p,m),m),p,atol=.0001,rtol=0.)

    def test_mapped_video(self):
        source=paths.source('pilot',0)
        with np.load(source) as f:
            np.testing.assert_array_equal(f['rgb'],control_h.rgb_array(source))

    def test_ground_truth_projection(self):
        for i in (0,8,15,27,31):
            sample=data_h.sample(OUT,'pilot',i)
            with np.load(paths.source('pilot',i)) as f:
                m=torch.from_numpy(sample['geometry'][0]).float()
                initial=agent_h.local_position(torch.from_numpy(sample['start']),m)
                path=initial+torch.from_numpy(f['actions']).cumsum(0)
                xy=agent_h.project(path,m)
                H=f['H']
                mat=H[1:]@np.linalg.inv(H[0])
                h=torch.tensor(mat,dtype=torch.float32)
                projected=agent_h.apply_chart(h,xy).numpy()
                np.testing.assert_allclose(projected,f['xy'][1:],atol=.002)
                self.assertTrue((sample['reference']<=np.arange(len(path))).all())
                self.assertEqual(sample['plane'].shape,(len(path),32))

    def test_removed_bank(self):
        with np.load(paths.source('pilot',0)) as f:
            frames=f['rgb']
        rows=paths.extract(frames,erase=True)
        with np.load(paths.path(OUT/'tracks'/'pilot',0)) as cache:
            np.testing.assert_allclose(rows['short'],cache['short'],atol=.0001)
            np.testing.assert_allclose(rows['long'][:48],cache['long'][:48],atol=.0001)
            np.testing.assert_allclose(rows['tracks'],cache['tracks'],atol=.001)
        self.assertTrue((rows['info'][48:,2]<=np.arange(1,49)).all())


class Memory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vision_g.prepare()
        cls.device='cuda' if torch.cuda.is_available() else 'cpu'
        cls.pilot=not (OUT/'locked.json').exists()
        cls.data=data_h.sample(OUT,'pilot',0,supervision=False)
        cls.batch=data_h.stack([cls.data],cls.device)

    def test_inputs(self):
        self.assertEqual(set(self.batch),{'visual','bank','motion','start','cue','chart','reference'})
        expected=json.loads((OUT/('pilot/selection.json' if self.pilot else 'locked.json')).read_text())
        self.assertEqual(expected['sources'],vision_g.sources())
        for arm in agent_h.ACTIVE:
            best=expected['best'][arm]
            self.assertAlmostEqual(best['score'],best['mean']+.2*best['p95']+.5*best['step'],places=5)
        self.assertEqual(expected['winner'],min(expected['best'],key=lambda k:expected['best'][k]['score']))

    @torch.inference_mode()
    def test_no_future_or_initial_click_reads(self):
        for a in agent_h.ACTIVE:
            net=runtime_h.restore(OUT,a,self.device,pilot=self.pilot)
            full=net(self.batch,a)[0]
            first=net(data_h.sequence(self.batch,31),a)
            torch.testing.assert_close(first[0],full[:,:31],atol=.005,rtol=0.)
            new={k:v[:,31:] if k!='start' else v+1000 for k,v in self.batch.items()}
            new['key']=self.batch['bank'].gather(1,new['reference'][...,None,None].expand(-1,-1,32,19))
            last=net(new,a,state=first[4])
            torch.testing.assert_close(last[0],full[:,31:],atol=.005,rtol=0.)

    @torch.inference_mode()
    def test_causal_live_replay_with_erase(self):
        player=runtime_h.Player(OUT,'H4',pilot=self.pilot)
        with np.load(paths.source('pilot',0)) as f:
            rgb,cmd,start=f['rgb'],f['actions'],f['xy'][0]
        rows=paths.extract(rgb,True)
        d=self.data
        with np.load(paths.path(OUT/'visual'/'pilot',0)) as vf:
            x=data_h.assemble(vf['desc'],vf['grid'],rows['tracks'],rows['info'],rows['short'],
                              rows['long'],start,cmd)
        x['reference'][48:]=np.maximum(x['reference'][48:],48)
        expected=infer_h.prediction(player.net,'H4',data_h.stack([x],self.device))[0][0]
        player.reset(rgb[0],start)
        actual=[start]
        for j,(frame,a) in enumerate(zip(rgb[1:],cmd)):
            if j==48:
                player.erase()
                self.assertTrue(all(r[0]>=48 for r in player.bank.refs))
            live=player.step(frame,a)
            actual.append(live['xy'])
            self.assertLessEqual(live['memory'],64)
            self.assertTrue(0.<=live['confidence']<=1.)
        np.testing.assert_allclose(np.stack(actual),expected,atol=.05,rtol=0.)
        self.assertTrue((d['start']==start).all())

    @torch.inference_mode()
    def test_erasure_and_no_read(self):
        single=runtime_h.restore(OUT,'H4',self.device,pilot=self.pilot)
        full=single(self.batch,'H4')[0]
        x=single(self.batch,'H4',ablate=True)[0]
        self.assertGreater((x-full).abs().max(),1.e-5)
        # A removed reference may not be silently retrieved later.
        outside=torch.zeros_like(self.batch['reference'])+48
        proposed=torch.maximum(self.batch['reference'],outside)
        self.assertTrue((proposed[:,48:]>=48).all())

    def test_h1_identity(self):
        d=infer_h.static(self.data,'A')
        np.testing.assert_allclose(runtime_h.local_path(d),np.tile(d['start'],(97,1)),atol=.001)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA graph check')
    def test_same_predictions_after_acceleration(self):
        with np.load(paths.source('val',0)) as f:
            frames,actions,click=f['rgb'],f['actions'],f['xy'][0]
        for a in agent_h.ARMS:
            fast=runtime_h.Player(OUT,a,pilot=self.pilot)
            eager=runtime_h.Player(OUT,a,pilot=self.pilot,accelerated=False)
            for p in (fast,eager):
                p.reset(frames[0],click)
            errors=[]
            steps=96 if a in ('H3','H4') else 8
            for t in range(steps):
                if t==steps//2:
                    fast.erase()
                    eager.erase()
                x,y=[p.step(frames[t+1],actions[t]) for p in (fast,eager)]
                errors.append(float(np.linalg.norm(x['xy']-y['xy'])))
                self.assertEqual(x['valid'],y['valid'])
                self.assertAlmostEqual(x['confidence'],y['confidence'],places=5)
            print(a,steps,'max replay difference',max(errors))
            self.assertLess(max(errors),.001)
            del fast,eager


if __name__=='__main__':
    unittest.main()
