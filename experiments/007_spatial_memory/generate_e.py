"""Generate independent, fully visible MuJoCo desk clips for 007-E."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_c2 as sim
else:
    import scene_c2 as sim


DEFAULT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "data_e"
START = {"test": 850000, "static": 851000, "long": 852000}
LENGTH = {"test": sim.N, "static": 4 * sim.N, "long": 4 * sim.N}


def schedule(split):
    """Balance motion and surface jointly, then permute before assigning seeds."""
    start = START[split]
    rng = np.random.default_rng([start, 712])
    if split == "test":
        cells = [(kind, surface, kind in sim.KINDS[:3] and rep < 2)
                 for kind in sim.KINDS[:4] for surface in sim.SURFACES for rep in range(4)]
    else:
        cells = [(split, surface, False) for surface in sim.SURFACES]
    for i, row in enumerate(rng.permutation(len(cells))):
        yield i, start + i, *cells[row]


def stress_labels(model, data, motion, kind, side, height):
    """Start at a valid C2 pose. Either hold it or move in a smooth closed loop."""
    n = LENGTH[kind]
    t = np.linspace(0, 2 * np.pi, n)
    for _ in range(100):
        base = sim._labels(model, data, motion, "translation", True, side, height)
        static = kind == "static"
        eye = np.repeat(base["eye"][:1], n, axis=0)
        axes = np.repeat(base["axes"][:1], n, axis=0)
        cup = np.repeat(base["cup"][:1], n, axis=0)
        if not static:
            # Three lateral sweeps combined with slower approach and roll.
            sign = motion.choice([-1, 1])
            eye[:, 0] += sign * motion.uniform(.09, .16) * np.sin(3 * t)
            eye[:, 1] += motion.uniform(.025, .05) * (1 - np.cos(t))
            eye[:, 2] += motion.uniform(.025, .06) * np.sin(2 * t)
            for i, phase in enumerate(t):
                r = [.055 * np.sin(3 * phase), sign * .06 * np.sin(2 * phase),
                     .07 * np.sin(phase)]
                axes[i] = axes[i] @ cv2.Rodrigues(np.array(r))[0]
            eye[-1], axes[-1] = eye[0], axes[0]
        anchors, focal = base["anchors"], base["focal"]
        local = (anchors[None] - eye[:, None]) @ axes
        z = -local[..., 2]
        if z.min() < .23:
            continue
        xy = (local[..., :2] * [focal, -focal] / z[..., None] + [319.5, 179.5]).astype("f")
        if (xy < 0).any() or (xy > [639, 359]).any():
            continue
        # Only accept desk contact points unobstructed throughout the path.
        data.mocap_pos[0] = cup[0]
        mj.mj_fwdPosition(model, data)
        ray_z = np.empty(z.shape, dtype="f")
        for i, pos in enumerate(eye):
            for j, vec in enumerate(anchors - pos):
                distance = np.linalg.norm(vec)
                hit = mj.mj_ray(model, data, pos, vec / distance, None, True, -1, None)
                ray_z[i, j] = z[i, j] * hit / distance
        if np.max(np.abs(ray_z - z)) < 1e-5:
            return dict(anchors=anchors, eye=eye, axes=axes, cup=cup, focal=focal,
                        xy=xy, vis=np.zeros(z.shape, np.uint8), target_z=z.astype("f"),
                        ray_z=ray_z)
    raise RuntimeError(f"Unable to sample {kind} motion")


def render(model, data, camera, template, seed, kind, surface, slow):
    """Use the 007-C2 layout, sensor model and motion sampler with scheduled surfaces."""
    layout, motion, sensor = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    obstacle = str(layout.choice(sim.OBSTACLES))
    side, height = sim._arrange(model, template, layout, surface, obstacle)
    if kind in ("long", "static"):
        labels = stress_labels(model, data, motion, kind, side, height)
    else:
        labels = sim._labels(model, data, motion, kind, slow, side, height)
    if labels["vis"].any():
        raise ValueError(f"Seed {seed} has hidden anchors")
    mj.mjr_uploadTexture(model, camera._mjr_context, 0)
    lut, noise, std, blur = sim._camera_effects(sensor)
    n = len(labels["eye"])
    rgb = np.empty((n, 360, 640, 3), np.uint8)
    small = np.empty((n, 126, 224, 3), np.uint8)
    for i, image in enumerate(rgb):
        model.cam_pos[0] = labels["eye"][i]
        mj.mju_mat2Quat(model.cam_quat[0], labels["axes"][i].ravel())
        data.mocap_pos[0] = labels["cup"][i]
        mj.mj_fwdPosition(model, data)
        camera.update_scene(data, camera="eye")
        camera.render(out=image)
        if blur:
            cv2.GaussianBlur(image, (3, 3), blur, dst=image)
        cv2.LUT(image, lut[i % len(lut), None], dst=image)
        samples = sensor.integers(0, 256, image.shape[:2], dtype=np.uint8)
        readout = cv2.LUT(samples, noise)
        cv2.add(image, cv2.merge([readout] * 3), dst=image, dtype=cv2.CV_8U)
        cv2.resize(image, (224, 126), dst=small[i], interpolation=cv2.INTER_AREA)
    return dict(**labels, rgb=rgb, small=small, seed=seed, kind=kind,
                fps=sim.scene.FPS, held_out=False, slow=slow, surface=surface,
                obstacle=obstacle, noise_std=std, blur=blur)


def generate(output):
    """Write archives atomically. Reject mismatches when resuming a previous run."""
    start = perf_counter()
    model, data, template = sim.renderer()
    with mj.Renderer(model, 360, 640) as camera:
        for split in START:
            folder = output / split
            folder.mkdir(parents=True, exist_ok=True)
            for i, seed, kind, surface, slow in schedule(split):
                path = folder / f"clip_{i:04d}.npz"
                if path.is_file():
                    with np.load(path) as clip:
                        if ((int(clip["seed"]), str(clip["kind"]), str(clip["surface"]),
                             bool(clip["slow"]), len(clip["vis"])) !=
                                (seed, kind, surface, slow, LENGTH[split])):
                            raise ValueError(f"Unexpected clip in {path}")
                    continue
                record = render(model, data, camera, template, seed, kind, surface, slow)
                sim._save(path, record)
                del record
                if i == 0 or (i + 1) % 8 == 0:
                    print(split, i + 1, "elapsed s", round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    cv2.setNumThreads(1)
    generate(parser.parse_args().output)
