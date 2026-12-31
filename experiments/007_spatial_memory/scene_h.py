"""007-H: matched starts and visible contacts with disappearing birth points.

One RGB stream at 15 Hz. H, eye, axes, mocap, world, projected birth position
and geometry are simulator labels. actions[t] moves the pet from t to t + 1.
"""
import argparse
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene_g as g
else:
    import scene_g as g

DEFAULT = g.DEFAULT.parent / "data_h"
COUNTS = dict(pilot=32, train=1024, val=128, test=256, long=48, unseen=32, trainlong=64)
SEEDS = dict(pilot=890000, train=891000, val=893000, test=894000, long=895000, unseen=896000,
             trainlong=897000)
SHORT = (("exit",)*8 + ("far",)*5 + ("hold",)*3 + ("weak",)*2 +
         ("disturbed",)*3 + ("loop",)*3 + ("visible",)*5 + ("matched",)*3)
LONG = ("sleep",)*6 + ("loop",)*5 + ("exit",)*5
UNSEEN = ("exit",)*8 + ("hold",)*3 + ("loop",)*3 + ("matched",)*18


def specification(seed):
    for split, start in SEEDS.items():
        i = seed - start
        if 0 <= i < COUNTS[split]:
            if split == "long":
                return LONG[i % 16], (450, 900, 1800)[i//16], -1
            if split == "trainlong":
                return LONG[i % 16], 240, -1
            if split == "unseen":
                return UNSEEN[i], 96, 14 + 3*((i-14)//3) if i >= 14 else -1
            return SHORT[i % 32], 96, (i//32)*32 + 29 if i % 32 >= 29 else -1
    raise ValueError(seed)


def layout_seed(seed):
    """The three arms of a matched triple share the first arm's environment."""
    _, _, pair = specification(seed)
    if pair == -1:
        return seed
    for split, start in SEEDS.items():
        if 0 <= seed-start < COUNTS[split]:
            return start + pair
    raise ValueError(seed)


def layout(m, d, template, seed):
    base = layout_seed(seed)
    kind, _, _ = specification(seed)
    rng = np.random.default_rng([base, 708])
    names = ("low_texture", "dots", "solid", "stripes") if kind == "weak" else g.sim.SURFACES
    surface, obstacle = str(rng.choice(names)), str(rng.choice(g.sim.OBSTACLES))
    side, _ = g.sim._arrange(m, template, rng, surface, obstacle)
    if kind == "exit":
        m.cam_fovy[0] = rng.uniform(44, 54)
    if kind == "disturbed":
        d.mocap_pos[0] = [side * rng.uniform(.31, .47), rng.uniform(-.26, -.08), 0.]
    else:
        d.mocap_pos[0] = [-side*rng.uniform(.47, .65), rng.uniform(-.28, .05), 0.]
    mj.mj_fwdPosition(m, d)
    return surface, obstacle


def _paths(rng, kind, n, unseen=False):
    """Candidate metric trajectories independent of rendered texture."""
    t = np.linspace(0., 1., n+1)
    frame = np.arange(n+1)
    sign = rng.choice([-1, 1])
    cycles = max(1, n//110)
    phase = 2*np.pi*t*cycles
    wave = np.sin(phase)
    bump = .5 - .5*np.cos(phase)
    target = rng.uniform([-.16, -.33], [.16, -.11])
    if kind in ("far", "exit"):
        distance = rng.uniform(.50, .68) if kind == "exit" else rng.uniform(.40, .64)
        k = rng.integers(int(np.ceil(distance*105)), 80)
        part = np.minimum(frame/k, 1.) - .5
        target[0] *= .42
        target[1] = rng.uniform(-.398, -.098)
        delta = np.stack([sign*distance*part, part*rng.uniform(-.09,.09)], 1)
        if n > 96:
            z = 2*np.pi*np.maximum(frame-k, 0)/rng.uniform(100, 180)
            delta[:, 0] += .035*np.sin(z)
            delta[:, 1] += .025*np.sin(2*z)
    elif kind == "matched":
        a = rng.uniform(-np.pi, np.pi) + np.arange(3)*2*np.pi/3
        starts = np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform(.115, .203)
        delta = starts[:, None, :] * (1.-np.minimum(frame/rng.integers(25, 76), 1.))[None, :, None]
    elif kind == "hold":
        delta = np.minimum(frame/rng.integers(33, 50), 1.)[:, None]*g.body._direction(rng)*rng.uniform(.16,.30)
    elif kind == "sleep":
        delta = np.zeros((n+1, 2))
    elif kind == "loop":
        # A closed ellipse. max step <= 9.9 mm.
        delta = np.stack([sign*rng.uniform(.082,.149)*wave, rng.uniform(.09,.21)*bump], 1)
        delta[-1] = delta[0]
    else:
        motion = str(rng.choice(["stop_go", "rectangle", "reversal", "piecewise", "varying"]))
        a = g.body._actions(rng, motion, n, False)[0]
        delta = np.vstack([np.zeros(2), a.cumsum(0, dtype=float)*.01])
    world = target + delta
    moving = kind == "exit"
    altitude = rng.uniform(.44, .595) if moving else rng.uniform(.48, .81)
    reach = rng.uniform(.23, .40) if moving else rng.uniform(.28, .65)
    yaw = rng.uniform(-.18,.18)
    pos = np.r_[target - reach*np.array([np.sin(yaw), np.cos(yaw)]), altitude]
    eye = np.tile(pos, (n+1, 1))
    ref = np.array([yaw, np.arctan2(reach, altitude), rng.uniform(-.06, .06)])
    angles = np.tile(ref, (n+1, 1))
    if moving:
        # Similar camera and body motion with extra sideways head turns.
        eye[:, 0] += delta[:, 0] * rng.uniform(.84, 1.13) + sign*rng.uniform(.04, .16)
    elif kind == "far":
        eye[:, 0] += delta[:, 0] * rng.uniform(.19, .84)
    if n > 96:
        wave = np.sin(phase + .66*np.sin(2*np.pi*t))
        bump = .5-.5*np.cos(phase - .86*np.sin(6*np.pi*t))
    eye += np.stack([wave, bump, wave], 1)*rng.uniform([-.116,-.103,-.056], [.116,.103,.056])
    angles += np.stack([wave, bump, wave], 1)*rng.uniform([-.24,-.11,-.105], [.24,.11,.105])
    if unseen:
        # Independent check on the centered initial/final views used in some primary tasks.
        angles[:, 0] += rng.choice([-1, 1])*rng.uniform(.12, .39)
        angles[:, 1] += rng.choice([-1, 1])*rng.uniform(.05, .22)
        eye[:, 0] += rng.uniform(-.14, .14) + rng.uniform(-.09, .09)*np.sin(4*np.pi*t)
        angles[:, 1] += rng.uniform(-.09, .09)*np.sin(6*np.pi*t)
    if kind in ("sleep", "loop"):
        angles[-1], eye[-1] = angles[0], eye[0]
    return world.reshape(-1,n+1,2), eye, angles


def paths(m, d, seed):
    base = layout_seed(seed)
    rng = np.random.default_rng([base, 709])
    kind, n, pair = specification(seed)
    focal = 180/np.tan(np.deg2rad(m.cam_fovy[0])/2)
    occupied = g._occupied(m, d)
    unseen = SEEDS["unseen"] <= seed < SEEDS["unseen"] + COUNTS["unseen"]
    mocap = np.tile(d.mocap_pos[0], (n+1, 1))
    if kind == "disturbed":
        mocap[:, 0] -= np.sign(mocap[0, 0])*.30*np.sin(np.linspace(0,np.pi,n+1))**2
    for _ in range(1200):
        worlds, eye, angles = _paths(rng, kind, n, unseen)
        if not g._clear(worlds, occupied):
            continue
        if kind == "disturbed" and np.min(np.abs(worlds[0,:,0]-mocap[:,0])) < .17:
            continue
        axes = g.camera_axes(*angles.T)
        H = g.matrices(eye, axes, focal)
        contacts = [g._visible(H, w, focal) for w in worlds]
        if any(c is None for c in contacts):
            continue
        if unseen and any(np.min(np.linalg.norm(c[[0,-1]]-[319.5,179.5],axis=1)) < 35
                          for c in contacts):
            continue
        selected = int(seed - base)
        xy, world = contacts[selected], worlds[selected]
        raw = H @ np.r_[world[0], 1.]
        if np.min(raw[:,2]) < .12:
            continue
        anchor = raw[:, :2] / raw[:, 2:]
        outside = np.any((anchor < 0) | (anchor > [639,359]), axis=1)
        if kind == "exit" and outside.sum() < (18 if n == 96 else n//2):
            continue
        if kind == "visible" and outside.any():
            continue
        if kind == "far" and np.max(np.linalg.norm(xy-anchor,axis=1)) < 150:
            continue
        if not all(g._rays(m,d,eye,w) for w in worlds):
            continue
        if kind == "disturbed":
            good = True
            for j, pos in enumerate(mocap):
                d.mocap_pos[0] = pos
                mj.mj_fwdPosition(m, d)
                if not g._rays(m,d,eye[j:j+1],world[j:j+1]):
                    good = False
                    break
            d.mocap_pos[0] = mocap[0]
            mj.mj_fwdPosition(m,d)
            if not good:
                continue
        return dict(seed=seed, kind=kind, pair=pair, focal=focal, H=H, eye=eye, axes=axes, angles=angles,
                    mocap=mocap, xy=xy.astype("f"), anchor=anchor.astype("f"), world=world,
                    actions=(np.diff(world,axis=0)*100).astype("f"))
    raise RuntimeError(f"Infeasible seed {seed} {kind}")


def generate(root, splits, start=0, stop=1024, stride=1):
    cv2.setNumThreads(1)
    m, d, template = g.sim.renderer()
    t0 = perf_counter()
    with mj.Renderer(m, 360, 640) as renderer:
        for split in splits:
            folder = root / split
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(start,min(stop,COUNTS[split]),stride):
                path = folder / f"group_{i:04d}.npz"
                seed = SEEDS[split]+i
                if path.exists():
                    with np.load(path) as f:
                        if int(f["seed"]) != seed:
                            raise RuntimeError(path)
                    continue
                surface, obstacle = layout(m,d,template,seed)
                data = paths(m,d,seed)
                mj.mjr_uploadTexture(m, renderer._mjr_context, 0)
                effects = g.sensor_effects(layout_seed(seed))
                n = len(data["actions"])
                rgb = np.empty((n+1, 360, 640, 3),np.uint8)
                for j, image in enumerate(rgb):
                    d.mocap_pos[0] = data["mocap"][j]
                    g.pose_camera(m,d,data["eye"][j],data["axes"][j])
                    renderer.update_scene(d,camera="eye")
                    renderer.render(out=image)
                    g.apply_sensor(image,effects,j,n)
                data.update(rgb=rgb, surface=surface, obstacle=obstacle, fps=15, step_m=.01,
                            radius_m=.025, blur=effects[-1],noise_std=effects[-2])
                g.sim._save(path,data)
                del data, rgb
                if i//stride%16 == 0 or i//stride == (COUNTS[split]-1)//stride or split == "long":
                    print(split, i, seed, round(perf_counter()-t0,1),"s",flush=True)


if __name__ == "__main__":
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--splits", nargs="+", choices=tuple(COUNTS), default=tuple(COUNTS))
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=1024)
    p.add_argument("--stride",type=int,default=1)
    args = p.parse_args()
    generate(args.data,args.splits,args.start,args.stop,args.stride)
