"""Study the input and lock plumbing without evaluating held-out trajectories."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

if __package__:
    from . import infer_j as infer
else:
    import infer_j as infer


class InferenceTest(unittest.TestCase):
    def test_all_locks_required_and_smoke_separate(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            (root/"D").mkdir()
            checkpoint = root/"D"/"best.pt"
            checkpoint.write_bytes(b"sample")
            spec = dict(arm="D", pilot=True, seed=70801, sha256=infer.body_f.digest(checkpoint))
            (root/"D"/"lock.json").write_text(json.dumps(spec))
            self.assertEqual(infer.locks(root, ["D"], True), {"D": spec})
            with self.assertRaises(FileNotFoundError):
                infer.locks(root, ["D", "C"], True)
            with self.assertRaises(ValueError):
                infer.locks(root, ["D"], False)
            with self.assertRaises(ValueError):
                infer.run(root, root, ["D"], ["fresh"], smoke=True)
            with self.assertRaises(ValueError):
                infer.run(root, root, ["D"], ["test"], limit=1)
            checkpoint.write_bytes(b"different")
            with self.assertRaises(ValueError):
                infer.locks(root, ["D"], True)

    def test_controls_match_independent_resizing_and_compositing(self):
        # Distinct background intensity for each camera step. Static controls use intensity zero.
        n = 5
        raw = np.stack([np.full(infer.FRAME, 20*k, np.uint8) for k in range(n+1)])
        arms = {k: (lambda x, roi, global_pool: x, None) for k in infer.INPUT}
        plans = {}
        for case in "ABCD":
            x = np.arange(n)*40 if case in "CD" else np.zeros(n)
            if case in "BD":
                x = x + 5*np.arange(n)
            plans[case] = (np.stack([100+x, np.full(n, 130)], axis=-1), np.full(n, 30.))
        with TemporaryDirectory(dir=Path.cwd()) as tmp, ThreadPoolExecutor(1) as pool:
            file = Path(tmp)/"test.npz"
            np.savez(file, rgb=raw)
            result = infer.observations(file, plans, lambda x: x.flatten(1), arms, "cpu", 2, pool)
            for arm, source in infer.INPUT.items():
                for case, (feet, diameters) in plans.items():
                    clean = np.broadcast_to(raw[0], raw[1:].shape) if case in "AC" else raw[1:]
                    expected = infer.cache_j.resized(clean, feet, diameters, source)
                    np.testing.assert_array_equal(result[arm, case][0].numpy().reshape(expected.shape), expected)
            with self.assertRaises(ValueError):
                list(infer.blocks(file, n-1, 3))


if __name__ == "__main__":
    unittest.main()
