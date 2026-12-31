"""007-G matched camera and body motion on visible MuJoCo desks, 15 Hz."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_f as body
else:
    import scene_f as body

sim = body.sim
DEFAULT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory" / "data_g"
COUNTS = dict(train=512, val=64, test=128, long=32)
SEEDS = dict(train=880000, val=881000, test=882000, long=883000)
CAMERAS = ("translation", "yaw", "pitch", "approach", "roll", "mixed", "return")
KINDS = body.KINDS


def schedule(split):
    """Reserve seven joint controls per block. Shuffle remaining camera and body independently."""
    rng = np.random.default_rng([SEEDS[split], 705])
    for base in range(0, COUNTS[split], 32):
        controls = [("translation", "back_forth", "cancel"),
                    ("translation", "back_forth", "aligned"),
                    ("translation", "back_forth", "opposite"),
                    ("return", "rectangle", "loop"), ("return", "rectangle", "loop"),
                    ("yaw", "straight", "hold"), ("mixed", "stop_go", "hold")]
        cams = rng.permutation(np.repeat(CAMERAS, [2, 4, 5, 5, 3, 5, 1]))
        motions = rng.permutation(np.repeat(KINDS, [3, 4, 5, 4, 3, 5, 1, 0]))
        rows = controls + [(str(c), str(k), "ordinary") for c, k in zip(cams, motions, strict=True)]
        rng.shuffle(rows)
        for offset, row in enumerate(rows):
            i = base + offset
            yield i, SEEDS[split] + i, *row


def _rng(seed, slot):
    return np.random.default_rng([int(seed), slot, 707])


def layout(m, d, template, seed):
    rng = _rng(seed, 0)
    surface = str(rng.choice(sim.SURFACES))
    obstacle = str(rng.choice(sim.OBSTACLES))
    side, _ = sim._arrange(m, template, rng, surface, obstacle)
    d.mocap_pos[0] = [-side*rng.uniform(.37, .65), rng.uniform(-.32, -.05), 0.]
    mj.mj_fwdPosition(m, d)
    return surface, obstacle


def camera_axes(yaw, tilt, roll):
    yaw, tilt, roll = np.broadcast_arrays(yaw, tilt, roll)
    right = np.stack([np.cos(yaw), -np.sin(yaw), np.zeros_like(yaw)], -1)
    back = np.stack([-np.sin(yaw)*np.sin(tilt), -np.cos(yaw)*np.sin(tilt), np.cos(tilt)], -1)
    right = np.cos(roll)[..., None]*right + np.sin(roll)[..., None]*np.cross(back, right)
    return np.stack([right, np.cross(back, right), back], axis=-1)


def pose_camera(m, d, eye, axes):
    m.cam_pos[0] = eye
    mj.mju_mat2Quat(m.cam_quat[0], np.ascontiguousarray(axes).ravel())
    mj.mj_fwdPosition(m, d)


def matrices(eye, axes, focal):
    K = np.array([[focal, 0., -319.5], [0., -focal, -179.5], [0., 0., -1.]])
    H = K @ np.swapaxes(axes, -2, -1)
    H[..., 2] = -(H @ eye[..., None])[..., 0]
    return H


def sensor_effects(seed):
    rng = _rng(seed, 1)
    return rng, *sim._camera_effects(rng)


def apply_sensor(image, effects, t, steps):
    rng, lut, noise, std, blur = effects
    if blur:
        cv2.GaussianBlur(image, (3, 3), blur, dst=image)
    cv2.LUT(image, lut[round(t*(len(lut)-1)/steps), None], dst=image)
    samples = rng.integers(0, 256, image.shape[:2], dtype=np.uint8)
    readout = cv2.LUT(samples, noise)
    cv2.add(image, cv2.merge([readout]*3), dst=image, dtype=cv2.CV_8U)


def _occupied(m, d):
    """Conservative expanded footprints for the desk props, including the mocap obstacle."""
    z = d.geom_xpos[:, 2]
    active = (z >= 0.) & (z < .6) & (np.abs(d.geom_xpos[:, 1]) < .55)
    active[:m.geom("desk").id+1] = False
    centers = d.geom_xpos[active, :2]
    sizes = m.geom_size[active, :2].copy()
    rotated = m.geom_type[active] == mj.mjtGeom.mjGEOM_CAPSULE
    sizes[rotated] = sizes[rotated].sum(-1)[:, None]
    cylinders = m.geom_type[active] == mj.mjtGeom.mjGEOM_CYLINDER
    sizes[cylinders, 1] = sizes[cylinders, 0]
    # Merge keys into a single envelope to keep per-candidate checks small.
    keys = (np.abs(centers[:, 0]) < .31) & (centers[:, 1] > .06) & (z[active] < .03)
    lower, upper = centers - sizes, centers + sizes
    if keys.any():
        lower = np.vstack([lower[~keys], lower[keys].min(0)])
        upper = np.vstack([upper[~keys], upper[keys].max(0)])
    return lower - .031, upper + .031


def _clear(world, boxes):
    if np.any(np.abs(world) > [.87, .50]):
        return False
    lo, hi = boxes
    return not np.any(((world[..., None, :] > lo) & (world[..., None, :] < hi)).all(-1))


def _rays(m, d, eye, world):
    v = np.zeros(3)
    for pos, contact in zip(eye, world):
        v[:2] = contact
        v -= pos
        distance = np.sqrt(v @ v)
        hit = mj.mj_ray(m, d, pos, v / distance, None, True, -1, None)
        v[2] = 0.
        if abs(hit - distance) > 1.e-5:
            return False
    return True


def _visible(H, world, focal):
    """Reserve an image margin for a 25 mm sphere centered over each contact."""
    raw = (H[..., :2] @ world[..., None])[..., 0] + H[..., 2]
    z = raw[..., 2]
    xy = raw[..., :2] / z[..., None]
    scale = np.sqrt(focal**2 + np.sum((xy - [319.5, 179.5])**2, axis=-1))
    margin = .05*scale/(z-.05) + 3.
    if (z <= .2).any() or (xy < margin[..., None]).any() or (xy > [639, 359] - margin[..., None]).any():
        return None
    return xy


def valid_pose(m, d, eye, axes, focal, world):
    world = np.asarray(world, float)
    return (_clear(world, _occupied(m, d)) and
            _visible(matrices(eye, axes, focal), world, focal) is not None and
            _rays(m, d, [eye], [world]))


def _commands(rng, kind, special, steps):
    a = body._actions(rng, kind, steps, False)[0]
    if special in ("cancel", "aligned", "opposite"):
        width = steps // (2 if steps == 96 else 10)
        distance = {"cancel": .144, "aligned": .258, "opposite": .176}[special]
        a[:] = 0.
        a[:, 0] = rng.choice([-1, 1])*distance/(.01*width)*np.where(np.arange(steps)//width%2, -1, 1)
    elif special == "hold" and kind == "straight":
        a[:] = 0.
        a[:rng.integers(22, 38)] = body._direction(rng)*rng.uniform(.54, .96)
    return a


def _trajectory(rng, camera, special, delta):
    n = len(delta)
    t = np.linspace(0, 1, n)
    if n > 100:
        t = t*4
    pos = rng.uniform([-.20, -.76, .48], [.20, -.50, .81])
    base = [-.8*pos[0]+rng.uniform(-.12, .12), np.arctan2(-pos[1]-rng.uniform(.03, .18), pos[2]),
            rng.uniform(-.08, .08)]
    angles = np.tile(base, (n, 1))
    eye = np.tile(pos, (n, 1))
    # Pure rotation and pure translation remain separable from the mixed motions.
    cycle = rng.uniform(.64, 1.18) if camera != "return" else 1.
    wave = np.sin(2*np.pi*t*cycle)
    pulse = .5 - .5*np.cos(2*np.pi*t*cycle)
    axis = rng.choice([-1, 1])*(pulse if rng.random() < .55 else wave)
    deg = np.pi/180
    if special in ("cancel", "aligned", "opposite"):
        factor = {"cancel": .98, "aligned": .52, "opposite": -.78}[special]
        eye[:, :2] += factor*delta
    elif camera == "translation":
        eye[:, 0] += axis*rng.uniform(.08, .15)
    elif camera == "approach":
        eye[:, 1] += axis*rng.uniform(.08, .15)
    elif camera == "yaw":
        angles[:, 0] += axis*rng.uniform(9, 20)*deg
    elif camera == "pitch":
        angles[:, 1] += axis*rng.uniform(6, 12)*deg
    elif camera == "roll":
        angles[:, 2] += axis*rng.uniform(4, 8)*deg
    else:
        eye[:, 0] += rng.uniform(-.15, .15)*wave
        eye[:, 1:] += pulse[:, None]*rng.uniform([-.15, -.08], [.15, .08])
        angles += np.stack([wave, pulse, axis], 1)*rng.uniform([-13, -8, -6], [13, 8, 6])*deg
        if camera == "return":
            eye[-1], angles[-1] = eye[0], angles[0]
    return eye, angles, camera_axes(*angles.T)


def paths(m, d, seed, camera, kind, special, steps):
    rng = _rng(seed, 2)
    focal = 180/np.tan(np.deg2rad(m.cam_fovy[0])/2)
    occupied = _occupied(m, d)
    for _ in range(1200):
        a = _commands(rng, kind, special, steps)
        delta = np.vstack([np.zeros(2), a.cumsum(0, dtype=float)*.01])
        eye, angles, axes = _trajectory(rng, camera, special, delta)
        H = matrices(eye, axes, focal)
        center = .5*(delta.min(0)+delta.max(0))
        for begin in rng.uniform([-.52, -.34], [.52, .09], (14, 2)) - center:
            world = (begin+delta).astype("f")
            static = np.broadcast_to(world[0], world.shape)
            if not _clear(world, occupied):
                continue
            moving = _visible(H, world, focal)
            if moving is None:
                continue
            anchored = _visible(H, static, focal)
            fixed = _visible(H[0], world, focal)
            if anchored is None or fixed is None:
                continue
            if np.linalg.norm(anchored - anchored[0], axis=1).max() < (7 if camera=="roll" else 14):
                continue
            if kind != "still" and np.linalg.norm(fixed-fixed[0], axis=1).max() < 18:
                continue
            if not (_rays(m, d, eye, static) and _rays(m, d, eye, world)
                    and _rays(m, d, np.broadcast_to(eye[0], eye.shape), world)):
                continue
            xy = np.stack([np.broadcast_to(fixed[0], fixed.shape), anchored, fixed, moving]).astype("f")
            return dict(eye=eye, angles=angles, axes=axes, H=H, focal=focal,
                        world=world, actions=a, xy=xy)
    raise RuntimeError(f"Infeasible motion seed {seed} {camera} {kind}")


def group(m, d, renderer, template, seed, camera, kind, special, steps):
    surface, obstacle = layout(m, d, template, seed)
    params = paths(m, d, seed, camera, kind, special, steps)
    mj.mjr_uploadTexture(m, renderer._mjr_context, 0)
    effects = sensor_effects(seed)
    rgb = np.empty((steps+1, 360, 640, 3), dtype=np.uint8)
    for t, image in enumerate(rgb):
        pose_camera(m, d, params["eye"][t], params["axes"][t])
        renderer.update_scene(d, camera="eye")
        renderer.render(out=image)
        apply_sensor(image, effects, t, steps)
    return dict(rgb=rgb, **params, seed=seed, camera=camera, kind=kind, special=special, surface=surface,
                obstacle=obstacle, fps=15, step_m=.01, radius_m=.025, blur=effects[-1], noise_std=effects[-2])


def generate(output, splits, start, stop, stride):
    cv2.setNumThreads(1)
    m, d, template = sim.renderer()
    t0 = perf_counter()
    with mj.Renderer(m, 360, 640) as renderer:
        for split in splits:
            folder = output / split
            folder.mkdir(parents=True, exist_ok=True)
            for i, seed, camera, kind, special in schedule(split):
                if i < start or i >= stop or (i-start)%stride:
                    continue
                path = folder / f"group_{i:04d}.npz"
                if path.exists():
                    with np.load(path) as f:
                        if int(f["seed"]) != seed or str(f["camera"]) != camera or str(f["kind"]) != kind:
                            raise RuntimeError(f"Unexpected archive {path}")
                    continue
                sample = group(m, d, renderer, template, seed, camera, kind, special,
                               450 if split == "long" else 96)
                sim._save(path, sample)
                if i < 3 or i%8 == 7 or i+1 == COUNTS[split]:
                    print(split, i+1, seed, camera, kind, round(perf_counter()-t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--splits", nargs="+", choices=tuple(COUNTS), default=tuple(COUNTS))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=max(COUNTS.values()))
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    generate(args.data, args.splits, args.start, args.stop, args.stride)
