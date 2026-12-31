"""007-F. Kinematic sphere on a stationary MuJoCo desk, 15 Hz.

Each static camera scene has one cached RGB frame with no body or overlay.
The sphere center is (world_x, world_y, radius_m). xy is the point directly
below it on the desk, including the initial click. actions[t] drives t -> t+1.
World geometry, H and the safe mask are simulator-only annotations.
"""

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


DEFAULT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "data_f"
COUNT = dict(train=2048, val=128, test=256, long=32)
SEEDS = dict(train=860000, val=863000, test=864000, long=865000)
STEP, RADIUS = .01, .025
KINDS = ("still", "straight", "varying", "stop_go", "reversal", "piecewise",
         "rectangle", "back_forth")


def schedule(split):
    """Counterfactual pairs first, then independent clips. Different splits share no seeds."""
    n, seed = COUNT[split], SEEDS[split]
    rng = np.random.default_rng(seed)
    paired = n // 8
    for i in range(0, paired, 2):
        yield i, seed + i, "stop_go", "fixed" if i % 8 == 0 else "varied", seed + i
    cuts = np.rint(np.cumsum([.1, .15, .15, .15, .1, .15, .1, .1]) * n).astype(int)
    counts = np.diff(np.r_[0, cuts])
    counts[3] -= paired
    kinds = rng.permutation(np.repeat(KINDS, counts))
    for i, kind in enumerate(kinds, paired):
        yield i, seed + i, str(kind), "fixed" if i % 4 == 0 else "varied", -1


def _direction(rng):
    angle = rng.integers(4) * np.pi / 2 if rng.random() < .45 else rng.uniform(0, 2*np.pi)
    return np.array([np.cos(angle), np.sin(angle)])


def _actions(rng, kind, n, paired):
    """Generate full sequences before choosing any start or consulting scene geometry."""
    a = np.zeros((n, 2), dtype=np.float32)
    unit = _direction(rng)
    speed = rng.uniform(.32, 1.) if rng.random() < .75 else 1.
    if kind == "still":
        pass
    elif kind in ("straight", "varying"):
        length = rng.integers(24, n + 1)
        speed = min(speed, rng.uniform(23, 59) / length)
        a[:length] = unit * speed
        if kind == "varying":
            phase = np.linspace(0, rng.uniform(1, 4) * np.pi, length)
            a[:length] *= (.6 + .4 * np.sin(phase))[:, None]
    elif kind == "stop_go":
        # Two bursts with a shared stopped tail for both branches of a pair.
        width = rng.integers(9, 22)
        start = rng.integers(width + 6, n - (30 if n == 96 else 180) - width)
        a[:width] = unit * speed
        a[start:start + width] = unit * speed
    elif kind == "reversal":
        turn = rng.integers(20, 46)
        a[:turn] = unit * speed
        a[turn:turn + rng.integers(12, 50)] = -unit * rng.uniform(.35, 1.)
    elif kind == "piecewise":
        i = 0
        while i < n:
            end = i + rng.integers(5, 23)
            a[i:end] = _direction(rng) * rng.uniform(.2, 1.)
            i = end
    elif kind in ("rectangle", "back_forth"):
        if kind == "rectangle":
            perpendicular = np.array([-unit[1], unit[0]]) * rng.choice([-1, 1])
            leg = unit * speed
            side = perpendicular * rng.uniform(.32, 1.)
            cycle = [leg, side, -leg, -side]
        else:
            cycle = [unit * speed, -unit * speed]
        repeats = 1 if n == 96 else 5
        pattern = np.repeat(cycle, n // (repeats * len(cycle)), axis=0)
        a[:repeats * len(pattern)] = np.tile(pattern, (repeats, 1))
    else:
        raise ValueError(kind)
    return np.stack([a, -a]) if paired else a[None]


def project(H, world):
    points = world @ H[:, :2].T + H[:, 2]
    return (points[..., :2] / points[..., 2:]).astype("f")


def _pose(m, d, rng, side, rig):
    eye, axes, cup = sim._poses(rng, "translation", False, side)
    eye, axes = eye[0], axes[0]
    if rig == "fixed":
        eye = np.array([0., -.65, .65])
        theta = np.arctan2(.55, .65)
        c, s = np.cos(theta), np.sin(theta)
        axes = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
        m.cam_fovy[0] = 54.
    m.cam_pos[0] = eye
    mj.mju_mat2Quat(m.cam_quat[0], axes.ravel())
    d.mocap_pos[0] = cup[0]
    mj.mj_fwdPosition(m, d)
    focal = 180 / np.tan(np.deg2rad(m.cam_fovy[0]) / 2)
    K = np.array([[focal, 0., -319.5], [0., -focal, -179.5], [0., 0., -1.]])
    H = K @ axes.T @ np.column_stack((np.eye(3)[:, :2], -eye))
    return H, focal


def _workspace(camera, m, H, focal):
    """Erode the visible desk by the projected sphere diameter, plus rounding margin.

    A contact at depth z has any point on its ball within 2r in 3D. The bound
    on its pixel distance includes the perspective term for off-axis points.
    The segmentation pass is used only to reject invalid simulator trajectories.
    """
    camera.enable_segmentation_rendering()
    labels = camera.render()
    camera.disable_segmentation_rendering()
    desk = ((labels[..., 0] == m.geom("desk").id) &
            (labels[..., 1] == mj.mjtObj.mjOBJ_GEOM)).astype("uint8")
    desk[[0, -1]] = 0
    desk[:, [0, -1]] = 0
    distance = cv2.distanceTransform(desk, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    y, x = np.ogrid[:360, :640]
    row = np.linalg.inv(H)[2]
    inverse_z = row[0] * x + row[1] * y + row[2]
    scale = np.sqrt(focal**2 + (x - 319.5)**2 + (y - 179.5)**2)
    diameter = 2 * RADIUS
    margin = diameter * scale * inverse_z / (1 - diameter * inverse_z)
    return (inverse_z > 0) & (distance > margin + 3)


def _paths(rng, H, safe, kind, steps, paired):
    for _ in range(800):
        actions = _actions(rng, kind, steps, paired)
        delta = np.pad(actions.cumsum(1, dtype=float) * STEP, ((0, 0), (1, 0), (0, 0)))
        # Center the bounding box at multiple randomized desk locations.
        center = (delta.min((0, 1)) + delta.max((0, 1))) / 2
        starts = rng.uniform([-.52, -.35], [.52, .15], (20, 2)) - center
        paths = (starts[:, None, None, :] + delta).astype("f")
        xy = project(H, paths)
        x, y = np.rint(xy).astype(int).transpose(3, 0, 1, 2)
        valid = safe[y.clip(0, 359), x.clip(0, 639)].all((1, 2))
        if valid.any():
            i = valid.argmax()
            return actions, paths[i], xy[i]
    raise RuntimeError(f"No visible {kind} trajectory found")


def _check_contacts(m, d, world, xy, focal):
    """Independently verify all saved clicks against MuJoCo pose and desk rays."""
    eye = d.cam_xpos[0]
    vectors = np.column_stack((world.reshape(-1, 2), np.zeros(world.size // 2))) - eye
    local = vectors @ d.cam_xmat[0].reshape(3, 3)
    pixels = local[:, :2] * [-focal, focal] / local[:, 2:] + [319.5, 179.5]
    if np.max(np.abs(pixels - xy.reshape(-1, 2))) > 5e-5:
        raise ValueError("Camera projection mismatch")
    lengths = np.linalg.norm(vectors, axis=1)
    for ray, length in zip(vectors / lengths[:, None], lengths):
        hit = mj.mj_ray(m, d, eye, ray, None, True, -1, None)
        if abs(hit - length) > 1e-5:
            raise ValueError("Contact does not lie on the visible desk")


def render(m, d, camera, template, seed, kind, rig, pair, steps):
    layout, pose, sensor, motion = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    surface = str(layout.choice(sim.SURFACES))
    obstacle = str(layout.choice(sim.OBSTACLES))
    side, _ = sim._arrange(m, template, layout, surface, obstacle)
    H, focal = _pose(m, d, pose, side, rig)
    mj.mjr_uploadTexture(m, camera._mjr_context, 0)
    camera.update_scene(d, camera="eye")
    rgb = camera.render()
    lut, noise, std, blur = sim._camera_effects(sensor)
    if blur:
        cv2.GaussianBlur(rgb, (3, 3), blur, dst=rgb)
    cv2.LUT(rgb, lut[0, None], dst=rgb)
    readout = cv2.LUT(sensor.integers(0, 256, rgb.shape[:2], dtype=np.uint8), noise)
    cv2.add(rgb, cv2.merge([readout] * 3), dst=rgb, dtype=cv2.CV_8U)
    safe = _workspace(camera, m, H, focal)
    actions, world, xy = _paths(motion, H, safe, kind, steps, pair >= 0)
    _check_contacts(m, d, world, xy, focal)
    for a, w, p in zip(actions, world, xy):
        yield dict(rgb=rgb, actions=a, world=w, xy=p, H=H, safe_mask=safe, seed=seed,
                   kind=kind, surface=surface, rig=rig, pair=pair, fps=sim.scene.FPS,
                   step_m=STEP, radius_m=RADIUS, noise_std=std, blur=blur, obstacle=obstacle,
                   eye=m.cam_pos[0].copy(), axes=d.cam_xmat[0].copy().reshape(3, 3), focal=focal)


def generate(output, splits=tuple(COUNT)):
    start = perf_counter()
    m, d, template = sim.renderer()
    with mj.Renderer(m, 360, 640) as camera:
        for split in splits:
            folder = output / split
            folder.mkdir(parents=True, exist_ok=True)
            steps = 450 if split == "long" else 96
            for i, seed, kind, rig, pair in schedule(split):
                paths = [folder / f"clip_{j:04d}.npz" for j in range(i, i + 1 + (pair >= 0))]
                for path in paths:
                    if path.exists():
                        with np.load(path) as old:
                            if (int(old["seed"]), str(old["kind"]), str(old["rig"]),
                                int(old["pair"]), len(old["actions"])) != (seed, kind, rig, pair, steps):
                                raise ValueError(f"Incompatible existing archive {path}")
                if all(path.exists() for path in paths):
                    continue
                records = render(m, d, camera, template, seed, kind, rig, pair, steps)
                for path, record in zip(paths, records, strict=True):
                    if not path.exists():
                        sim._save(path, record)
                if i == 0 or (i + len(paths)) % 64 == 0 or i + len(paths) == COUNT[split]:
                    print(split, i + len(paths), "elapsed s", round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--splits", nargs="+", choices=tuple(COUNT), default=tuple(COUNT))
    cv2.setNumThreads(1)
    args = parser.parse_args()
    generate(args.output, args.splits)
