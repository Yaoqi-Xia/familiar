"""Disjoint simulation splits and deterministic 007-C sampling. No image overlays."""

from collections import Counter
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch


STAGES = ("simple", "mixed", "occlusion", "all")
SIZES = {"train": 512, "val": 64, "test": 64}


def order(epoch, kinds, seed):
    """Each pass uses 512 selections. Cycle eligible clips before repeating them."""
    assert 1 <= epoch <= 12
    stage = (epoch - 1) // 3
    if stage <= 1:
        active = np.arange(128 * (stage + 1))
    elif stage == 2:
        active = np.flatnonzero(np.asarray(kinds) != "out_of_view")
    else:
        active = np.arange(512)
    rng = np.random.default_rng([seed, epoch, 1])
    return np.concatenate([rng.permutation(active) for _ in range(1 + 511 // len(active))])[:512]


class Clips:
    """Keep only reduced RGB, clicks and labels in CPU memory during optimization."""

    def __init__(self, folder: Path, capacity=None):
        self.folder = folder
        n = SIZES[folder.name] if capacity is None else capacity
        self.small = torch.empty(n, 48, 126, 224, 3, dtype=torch.uint8)
        self.xy = np.empty((n, 48, 4, 2), np.float32)
        self.vis = np.empty((n, 48, 4), np.int64)
        self.kinds = []
        self.seeds = set()

    def load(self, count, timeout=0, *, extra_folder=None, held_out=None):
        """Accept only complete, atomically published files from the renderer."""
        deadline = monotonic() + timeout
        for i in range(len(self.kinds), count):
            if extra_folder is None:
                path = self.folder / f"clip_{i:04d}.npz"
            else:
                path = extra_folder / f"clip_{i - 512:04d}.npz"
            while not path.is_file():
                if monotonic() > deadline:
                    raise FileNotFoundError(f"Missing scene {path}")
                sleep(2)
            with np.load(path, allow_pickle=False) as clip:
                seed = int(clip["seed"])
                if seed in self.seeds or int(clip["fps"]) != 15:
                    raise ValueError(f"Bad scene identity or sampling rate {path}")
                expected = (self.folder.name != "train" and i >= 48) if held_out is None else held_out
                if bool(clip["held_out"]) != expected:
                    raise ValueError(f"Unexpected material split {path}")
                frames = clip["small"]
                if frames.shape != (48, 126, 224, 3) or frames.dtype != np.uint8:
                    raise ValueError(f"Bad RGB {path}")
                self.small[i].numpy()[:] = frames
                self.xy[i], self.vis[i] = clip["xy"], clip["vis"]
                if self.vis[i, 0].any() or not np.isin(self.vis[i], [0, 1, 2]).all():
                    raise ValueError(f"Bad query or visibility class {path}")
                if not np.isfinite(self.xy[i]).all():
                    raise ValueError(f"Nonfinite position {path}")
                self.kinds.append(str(clip["kind"].item()))
                self.seeds.add(seed)
        print(self.folder.name, "loaded", len(self.kinds), Counter(self.kinds), flush=True)

    def summary(self):
        status = self.vis[:len(self.kinds)]
        return dict(seeds=sorted(self.seeds), counts=dict(Counter(self.kinds)),
                    labels=np.bincount(status.ravel(), minlength=3).tolist())

    def batch(self, indices, rng=None, stage=0):
        """Return normalized RGB and supervision. Augment the whole clip consistently."""
        index = torch.as_tensor(indices, dtype=torch.long)
        reduced = self.small.index_select(0, index).cuda(non_blocking=True)
        video = reduced.float().permute(0, 1, 4, 2, 3) / 127.5 - 1
        coords = torch.from_numpy(self.xy[indices]).cuda(non_blocking=True)
        coords = (coords + .5) * .35 - .5
        coords[..., 1] += 49
        labels = torch.from_numpy(self.vis[indices]).cuda(non_blocking=True)
        if rng is not None:
            if rng.random() < .5:
                video = video.flip(-1)
                coords[..., 0] = 223 - coords[..., 0]
            gain = rng.uniform(.90, 1.10)
            video = ((video + 1) * gain - 1).clamp(-1, 1)
            if stage >= 2 and rng.random() < .3:
                # Short exposure blur blends only past frames in the same clip.
                alpha = rng.uniform(.1, .32)
                video = torch.cat([video[:, :1], video[:, 1:].lerp(video[:, :-1], alpha)], dim=1)
        return torch.nn.functional.pad(video, (0, 0, 49, 49), value=-1), coords, labels
