"""Generate the sealed 007-D confirmation split using the 007-C2 diverse sampler."""

import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_c2
else:
    import scene_c2


FIRST_SEED = 840000
DEFAULT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "data_d" / "fresh"


def generate(output: Path):
    """Draw a new motion order and fresh scenes without opening any archives."""
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([FIRST_SEED, 712])
    motions = rng.permutation(np.repeat(scene_c2.KINDS, (8, 8, 8, 8, 16, 16)))
    model, data, template = scene_c2.renderer()
    with mj.Renderer(model, 360, 640) as camera:
        for index, motion in enumerate(motions):
            slow = motion in scene_c2.KINDS[:3] and rng.random() < .46
            path = output / f"clip_{index:04d}.npz"
            if path.exists():
                raise FileExistsError(path)
            record = scene_c2._expanded(model, data, camera, template,
                                        FIRST_SEED + index, str(motion), slow)
            scene_c2._save(path, record)
            if (index + 1) % 16 == 0:
                print(f"Published {index + 1} of {len(motions)} clips", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    cv2.setNumThreads(1)
    generate(parser.parse_args().output)
