"""Sanity checks for 007-K measurement, isolation, locked heads and streaming."""
import hashlib
import unittest
import zipfile

import numpy as np
import torch

import agent_h
import data_h
import projection_k as k
import scale_i
import tracks_h as paths
import train_k
import vision_g
import holdout_k


class Supervision(unittest.TestCase):
    def test_label_guard(self):
        for split in ('test','fresh','long','unseen','reg'):
            with self.assertRaises(ValueError):
                k.development(split,'cpu')

    def test_cache_alignment(self):
        for split in ('train','trainlong'):
            with zipfile.ZipFile(k.ARCHIVE / f'data_h_{split}_labels.zip') as labels:
                row = k.source(split,4,labels)
                np.testing.assert_allclose(row['motion'],np.diff(row['world_cm'],axis=0),atol=.00002)
                self.assertEqual(len(row['geometry']),len(row['motion'])+1)
                self.assertNotIn('world_cm',data_h.INPUTS)
                self.assertTrue((row['match']<=row['plane']).all())

    def test_plane_labels(self):
        row = k.source('pilot',2)
        with np.load(paths.source('pilot',2)) as labels:
            h = labels['H'][0]
            m = torch.tensor(row['geometry'][0])
            self.assertLess(np.nanmax(k.probe_geometry(h,m)),.001)
            delta = k.grid('cpu').double() - torch.as_tensor(row['world_cm'][0])
            click = torch.tensor(row['start'],dtype=torch.float64)
            pixel = agent_h.project(agent_h.local_position(click,m) + delta,m)
            uv = scale_i.project(h, k.grid('cpu').numpy()/100)
            np.testing.assert_allclose(uv,pixel.numpy(),atol=.001)
            error,keep = k.point_errors(click[None],delta[None],m[None],m[None])
            self.assertEqual(keep.shape,(1,64))
            self.assertGreater(int(keep.sum()),0)
            self.assertEqual(float(error.abs().max()),0.)

    @unittest.skipUnless((holdout_k.OUT/'scores.json').exists(), 'Requires the K holdout')
    def test_holdout_is_new(self):
        def descriptor(file):
            with np.load(file) as f:
                return hashlib.sha256(f['desc'][0].astype('f').tobytes()).digest()
        seen = set()
        for split,count in k.COUNTS.items():
            root = k.prepare_j.OUT if split=='fresh' else paths.OUT
            for i in range(count):
                seen.add(descriptor(paths.path(root/'visual'/split,i)))
        new = set()
        for i in range(holdout_k.COUNT):
            loc = paths.path(holdout_k.OUT/'observations',i)
            new.add(descriptor(loc))
            with np.load(loc) as row:
                self.assertEqual(int(row['seed']),holdout_k.START+i)
                self.assertNotIn('rgb',row.files)
        self.assertFalse(new & seen)
        self.assertEqual(len(new),120)


class Heads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vision_g.prepare()
        cls.nets = {a:train_k.restore(k.OUT/'seed_70801',a,'cpu') for a in 'ABCD'}
        cls.batch = data_h.stack([k.source('pilot',0)],'cpu')

    def test_frozen(self):
        base = self.nets['A'].state_dict()
        for arm in 'BCD':
            net = self.nets[arm]
            changed = {n for n,v in net.state_dict().items() if not torch.equal(v,base[n])}
            self.assertEqual(set(net.state_dict()),set(base))
            expected = ('space.calibrate.',) if arm=='B' else ('space.calibrate.', 'correct.')
            self.assertTrue(all(n.startswith(expected) for n in changed))
            self.assertTrue(any(n.startswith('space.calibrate.') for n in changed))
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
        for arm in 'CD':
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(
                self.nets[arm].space.parameters(),self.nets['B'].space.parameters(),strict=True)))

    def test_no_residual(self):
        b = self.batch
        xy,cnf,*_ = self.nets['C'](b,'H3')
        m,q = self.nets['B'].initialize(b['visual'][:,0],b['start'])
        projected = agent_h.project(q[:,None]+b['motion'].cumsum(1),m[:,None])
        expected = agent_h.apply_chart(b['chart'][:,:,0],projected)
        torch.testing.assert_close(xy,expected,rtol=0,atol=1e-5)
        torch.testing.assert_close(cnf,self.nets['B'](b,'H3')[1])

    def test_causal(self):
        for model in self.nets.values():
            full = model(self.batch,'H3')[0]
            first = data_h.sequence(self.batch,19)
            p,_,_,_,state,_ = model(first,'H3')
            rest = {n:v[:,19:] for n,v in self.batch.items() if n!='start'}
            q = model(rest,'H3',state=state)[0]
            torch.testing.assert_close(torch.cat((p,q),1),full,atol=.001,rtol=0)

    def test_trainable(self):
        net = self.nets['D']
        for stage,key in ((1,'space.calibrate.'),(2,'correct.')):
            train_k.freeze(net,stage)
            self.assertTrue(all(p.requires_grad == n.startswith(key)
                                for n,p in net.named_parameters()))
        net.requires_grad_(False)


if __name__ == '__main__':
    unittest.main()
