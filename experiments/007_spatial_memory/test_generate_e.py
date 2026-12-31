"""007-E simulation integrity checks. No predictor or checkpoint is used."""

from collections import Counter
import unittest
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import generate_e as gen
else:
    import generate_e as gen


class VisibleDeskTest(unittest.TestCase):
    def test_motion_surface_balance(self):
        seeds = set()
        for split, total in (("test", 128), ("static", 8), ("long", 8)):
            schedule = list(gen.schedule(split))
            self.assertEqual(schedule, list(gen.schedule(split)))
            self.assertEqual([s[0] for s in schedule], list(range(total)))
            motions = gen.sim.KINDS[:4] if split == "test" else [split]
            self.assertEqual(Counter((s[2], s[3]) for s in schedule),
                             {(k, surface): 4 if split == "test" else 1
                              for k in motions for surface in gen.sim.SURFACES})
            unique = {s[1] for s in schedule}
            self.assertEqual(len(unique), total)
            self.assertTrue(seeds.isdisjoint(unique))
            seeds.update(unique)
        self.assertTrue(set(range(850000, 850128)).issubset(seeds))

    @unittest.skipUnless((gen.DEFAULT / "long" / "clip_0007.npz").is_file(),
                         "Requires generated 007-E clips")
    def test_archive_geometry(self):
        for split, n in gen.LENGTH.items():
            folder = gen.DEFAULT / split
            self.assertEqual(len(list(folder.glob("clip_*.npz"))), len(list(gen.schedule(split))))
            for i, seed, kind, surface, slow in gen.schedule(split):
                path = folder / f"clip_{i:04d}.npz"
                with self.subTest(clip=path):
                    with ZipFile(path) as archive:
                        for field, shape in (("rgb", (n, 360, 640, 3)), ("small", (n, 126, 224, 3))):
                            with archive.open(field + ".npy") as f:
                                self.assertEqual(np.lib.format.read_magic(f), (1, 0))
                                spec = np.lib.format.read_array_header_1_0(f)
                                self.assertEqual(spec, (shape, False, np.dtype("uint8")))
                    with np.load(path) as data:
                        self.assertEqual((int(data["seed"]), str(data["kind"]), str(data["surface"]),
                                          bool(data["slow"]), int(data["fps"])),
                                         (seed, kind, surface, slow, 15))
                        xy, vis = data["xy"], data["vis"]
                        self.assertEqual((xy.shape, xy.dtype), ((n, 4, 2), np.float32))
                        self.assertEqual((vis.shape, vis.dtype), ((n, 4), np.uint8))
                        self.assertFalse(vis.any())
                        self.assertTrue(np.all((xy >= 0) & (xy <= [639, 359])))
                        self.assertTrue(np.all(data["anchors"][:, 2] == 0))
                        # Backproject the saved pixel, then compare the world-space
                        # ray endpoint with the intended desk contact point.
                        rays = np.empty((n, 4, 3), float)
                        rays[..., :2] = (xy - [319.5, 179.5]) * [1, -1] / data["focal"]
                        rays[..., 2] = -1.
                        axes = data["axes"]
                        np.testing.assert_allclose(np.linalg.det(axes), 1., atol=1e-9)
                        world = data["eye"][:, None] + data["ray_z"][..., None] * (
                            rays @ axes.transpose(0, 2, 1))
                        np.testing.assert_allclose(world, np.broadcast_to(data["anchors"], world.shape),
                                                   rtol=0, atol=1e-5)
                        np.testing.assert_allclose(data["target_z"], data["ray_z"], atol=1e-5)
                        if split == "static":
                            self.assertEqual(np.ptp(xy, axis=0).max(), 0.)
                        else:
                            self.assertGreaterEqual(np.ptp(xy, axis=0).max(), 17.)
                        if split == "long":
                            np.testing.assert_array_equal(xy[0], xy[-1])


if __name__ == "__main__":
    unittest.main()
