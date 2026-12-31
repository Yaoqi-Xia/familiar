"""Geometry, controls and image replay checks for the 007-H dataset."""
from collections import Counter
import unittest
from zipfile import ZipFile

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_h as h
else:
    import scene_h as h

g = h.g


def labels(file):
    """Inspect shape and payload length without loading gigabytes of video pixels."""
    with np.load(file) as z:
        result = {k: z[k] for k in z.files if k != "rgb"}
    with ZipFile(file) as z:
        entry = z.getinfo("rgb.npy")
        with z.open(entry) as f:
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            if version != (1,0) or fortran or dtype != np.uint8 or np.prod(shape)+f.tell() != entry.file_size:
                raise ValueError(file)
            result.update(rgb_shape=shape, rgb_crc=entry.CRC)
    return result


def archive(split, i):
    return h.DEFAULT / split / f"group_{i:04d}.npz"


class MemorySceneTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_schedule(self):
        all_seeds = set()
        prior_layouts = set()
        frames = 0
        for split,count in h.COUNTS.items():
            layouts = set()
            matched = Counter()
            for i in range(count):
                seed = h.SEEDS[split]+i
                self.assertNotIn(seed,all_seeds)
                all_seeds.add(seed)
                kind, steps, pair = h.specification(seed)
                frames += steps+1
                base = h.layout_seed(seed)
                layouts.add(base)
                if kind == "matched":
                    matched[pair] += 1
                    self.assertEqual(base,h.SEEDS[split]+pair)
                else:
                    self.assertEqual(base,seed)
                    self.assertEqual(pair,-1)
            self.assertFalse(prior_layouts.intersection(layouts))
            prior_layouts.update(layouts)
            if matched:
                self.assertEqual(set(matched.values()),{3})
        self.assertEqual(frames,208656)
        self.assertEqual(len(all_seeds),1584)
        self.assertEqual(len(prior_layouts),1482)

    def check_labels(self, part, index, z):
        seed = h.SEEDS[part]+index
        kind, steps, pair = h.specification(seed)
        n = steps+1
        self.assertEqual((z["seed"],z["kind"],z["pair"]),(seed,kind,pair))
        self.assertEqual((z["fps"],z["step_m"],z["radius_m"]),(15,.01,.025))
        self.assertEqual(z["rgb_shape"],(n,360,640,3))
        eye, axes, world, actions = (z[k] for k in ("eye","axes","world","actions"))
        self.assertEqual(actions.shape,(steps,2))
        self.assertEqual(actions.dtype,np.float32)
        np.testing.assert_allclose(np.diff(world,axis=0),actions*.01,atol=1.e-8)
        self.assertLessEqual(np.linalg.norm(actions,axis=1).max(),1.000001)
        np.testing.assert_allclose(axes.transpose(0,2,1)@axes,np.tile(np.eye(3),(n,1,1)),atol=1.e-12)
        xy, birth = z["xy"], z["anchor"]
        self.assertTrue(((xy>3) & (xy<[636,356])).all())
        self.assertTrue(np.array_equal(xy[0],birth[0]))
        for pixels, true in ((xy,world),(birth,np.tile(world[0],(n,1)))):
            # Backprojection from camera rotation and focal length without H.
            v = (pixels-[319.5,179.5])/[z["focal"],-z["focal"]]
            rays = (axes @ np.column_stack([v,-np.ones(n)])[...,None])[...,0]
            desk = eye - rays*eye[:,2:]/rays[:,2:]
            np.testing.assert_allclose(desk[:,:2],true,atol=1.e-6,rtol=0)
            p = (z["H"] @ np.column_stack((true,np.ones(n)))[...,None])[...,0]
            np.testing.assert_allclose(p[:,:2]/p[:,2:],pixels,atol=.0002,rtol=0)
        hidden = ((birth<0)|(birth>[639,359])).any(-1)
        if kind == "exit":
            self.assertGreaterEqual(hidden.sum(),18 if steps==96 else steps//2)
        if kind == "visible":
            self.assertFalse(hidden.any())
        if kind == "far":
            self.assertGreaterEqual(np.linalg.norm(xy-birth,axis=1).max(),149.999)
        if kind == "hold":
            self.assertFalse(actions[-40:].any())
            self.assertTrue(actions.any())
        if kind == "disturbed":
            self.assertGreater(np.ptp(z["mocap"][:,0]),.29)
        if kind in ("loop","sleep"):
            np.testing.assert_allclose(xy[-1],xy[0],atol=.0001)
            self.assertEqual(actions.any(),kind=="loop")
        if part=="unseen":
            self.assertGreaterEqual(np.min(np.linalg.norm(xy[[0,-1]]-[319.5,179.5],axis=1)),34.999)
        centered = np.linalg.norm(xy-[319.5,179.5],axis=1)<.01
        return n, int(hidden.sum()), int(centered[1:].sum()), int(centered[0]), int(centered[-1])

    def verify(self,split):
        count = h.COUNTS[split]
        if len(list((h.DEFAULT/split).glob("group_*.npz"))) != count:
            self.skipTest(f"Requires the {split} partition")
        triples = {}
        totals = np.zeros(5,dtype=int)
        for i in range(count):
            with self.subTest(split=split,i=i):
                z = labels(archive(split,i))
                totals += self.check_labels(split,i,z)
                p = int(z["pair"])
                if p >= 0:
                    triples.setdefault(p,[]).append(z)
        for p, group in triples.items():
            with self.subTest(split=split,pair=p):
                self.assertEqual(len(group),3)
                self.assertEqual(len({x["rgb_crc"] for x in group}),1)
                self.assertEqual(len({tuple(x["xy"][0]) for x in group}),3)
                for other in group[1:]:
                    np.testing.assert_array_equal(group[0]["eye"],other["eye"])
                    np.testing.assert_array_equal(group[0]["axes"],other["axes"])
                    np.testing.assert_array_equal(group[0]["xy"][-1],other["xy"][-1])
        print(split,"frames / birth outside / centered after init / centered starts / centered ends",
              totals.tolist(),"matched triples",len(triples))

    def test_pilot(self):
        self.verify("pilot")

    def test_off_center(self):
        self.verify("unseen")

    def test_training(self):
        self.verify("train")

    def test_training_long(self):
        self.verify("trainlong")

    def test_val(self):
        self.verify("val")

    def test_short(self):
        self.verify("test")

    def test_long(self):
        self.verify("long")

    def test_reconstruct(self):
        """Active mocap and static scenes reconstruct their saved RGB samples."""
        m, d, template = g.sim.renderer()
        with mj.Renderer(m,360,640) as renderer:
            for i in (0,18,22,31):
                file = archive("pilot",i)
                if not file.exists():
                    self.skipTest("Requires pilot archives")
                z = labels(file)
                seed = int(z["seed"])
                surf, obj = h.layout(m,d,template,seed)
                self.assertEqual((surf,obj),(z["surface"],z["obstacle"]))
                data = h.paths(m,d,seed)
                for key in data:
                    np.testing.assert_array_equal(data[key],z[key])
                effects = g.sensor_effects(h.layout_seed(seed))
                mj.mjr_uploadTexture(m,renderer._mjr_context,0)
                with np.load(file) as f:
                    rgb = f["rgb"]
                for t in range(97):
                    if t not in (0,28,48,81,96):
                        effects[0].integers(0,256,(360,640),dtype=np.uint8)
                        continue
                    d.mocap_pos[0] = data["mocap"][t]
                    g.pose_camera(m,d,data["eye"][t],data["axes"][t])
                    renderer.update_scene(d,camera="eye")
                    image = renderer.render()
                    g.apply_sensor(image,effects,t,96)
                    np.testing.assert_array_equal(image,rgb[t])

    def test_raster(self):
        """Independently render 10 mm spheres using the simulated lens and rotation."""
        m = mj.MjModel.from_xml_string("""
          <mujoco>
            <statistic extent="2"/>
            <visual><global offwidth="640" offheight="360"/></visual>
            <worldbody>
              <camera name="check"/>
              <body mocap="true"><geom type="sphere" size=".01"/></body>
            </worldbody>
          </mujoco>""")
        d = mj.MjData(m)
        errors = []
        with mj.Renderer(m,360,640) as camera:
            camera.enable_segmentation_rendering()
            for i in range(32):
                file = archive("pilot",i)
                if not file.exists():
                    self.skipTest("Requires pilot archives")
                z = labels(file)
                m.cam_fovy[0] = np.rad2deg(2*np.arctan(180/z["focal"]))
                for t in range(0,97,12):
                    m.cam_pos[0] = z["eye"][t]
                    mj.mju_mat2Quat(m.cam_quat[0],z["axes"][t].ravel())
                    d.mocap_pos[0,:2] = z["world"][t]
                    mj.mj_forward(m,d)
                    camera.update_scene(d,camera="check")
                    y,x = np.nonzero(camera.render()[...,0]==0)
                    self.assertTrue(len(x),(i,t))
                    errors.append(np.linalg.norm(z["xy"][t]-[x.mean(),y.mean()]))
        print("Independent raster",len(errors),"median / P95 / max",np.percentile(errors,[50,95,100]))
        self.assertLess(max(errors),.5)


if __name__ == "__main__":
    unittest.main()
