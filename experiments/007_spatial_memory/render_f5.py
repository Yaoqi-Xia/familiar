"""Fresh static MuJoCo desks for the frozen 007-F5 diagnostics."""

import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_f
else:
    import scene_f


def generate(folder, count=192):
    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=True)
    m, d, template = scene_f.sim.renderer()
    with mj.Renderer(m, 360, 640) as camera:
        for index in range(count):
            path = folder / f"scene_{index:04d}.npz"
            seed = 875000 + index
            rig = "fixed" if index % 4 == 0 else "varied"
            if path.exists():
                with np.load(path) as old:
                    if old["seed"] != seed or old["rig"] != rig:
                        raise ValueError(path)
                continue
            # Reuse exactly the F appearance, camera and safe contact sampling process.
            row = next(scene_f.render(m, d, camera, template, seed, "still", rig, -1, 96))
            record = {k: v for k, v in row.items() if k not in ("actions", "world", "xy", "pair", "kind")}
            scene_f.sim._save(path, record)
            if (index + 1) % 32 == 0:
                print("Fresh desks", index + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=scene_f.DEFAULT.parent / "data_f5")
    generate(parser.parse_args().data)
