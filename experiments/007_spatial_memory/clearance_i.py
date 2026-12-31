"""Independent geometric audit of 007-I target paths, without predictions or RGB."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from . import scene_h as sim
else:
    import scene_h as sim


OUT = sim.DEFAULT.parent / "scale_20261228" / "clearance"
CENTER = np.array([319.5, 179.5])
SPLITS = ("val", "test", "unseen", "long")


def body_length(eye, axes, focal):
    """At the optical axis the local area factor is f² cos(tilt) / range²."""
    cosine = axes[2, 2]
    if not (cosine > 0 and eye[2] > 0 and focal > 0):
        raise ValueError("The first optical axis must point down toward the tabletop")
    return 24 * (eye[2] / cosine) / (focal * np.sqrt(cosine))


def camera_check(world, radius, eye, axes, focal):
    """Project contacts and test a tangent sphere against all four frustum planes."""
    foot = np.column_stack([world, np.zeros(len(world))])
    camera = np.einsum("ti,tij->tj", foot - eye, axes)
    center = camera + radius * axes[:, 2]
    z = -camera[:, 2:]
    if (z <= 0).any():
        raise ValueError("Contact behind the camera")
    xy = CENTER + camera[:, :2] * [focal, -focal] / z
    margin = -center[:, 2:] * CENTER - focal * np.abs(center[:, :2])
    fits = (margin >= radius * np.hypot(CENTER, focal)).all(axis=1)
    return foot, xy, fits


def ellipsoid_distance(point, radii):
    """Closest exterior distance from local coordinates via a scalar multiplier."""
    if np.sum((point / radii)**2) <= 1:
        return 0.
    lo, hi = 0., np.linalg.norm(radii * point)
    for _ in range(42):
        mid = (lo + hi) * .5
        if np.sum((radii * point / (radii**2 + mid))**2) > 1:
            lo = mid
        else:
            hi = mid
    return np.linalg.norm(point * hi / (radii**2 + hi))


def distance(kind, size, p):
    """Distance to the solid prop in its own local coordinates."""
    if kind == mj.mjtGeom.mjGEOM_BOX:
        return np.linalg.norm(np.maximum(np.abs(p) - size, 0.))
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        return np.hypot(max(np.linalg.norm(p[:2]) - size[0], 0.), max(abs(p[2]) - size[1], 0.))
    if kind == mj.mjtGeom.mjGEOM_CAPSULE:
        return max(0., np.hypot(np.linalg.norm(p[:2]), max(abs(p[2]) - size[1], 0.)) - size[0])
    if kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
        return ellipsoid_distance(p, size)
    raise ValueError(f"Unknown prop shape {kind}")


def check(m, d, world, length, camera, mocap):
    """Check every sampled pose, using the recorded moving obstacle for that frame."""
    radius = length / 2
    eye, axes, focal = camera
    foot, xy, framed = camera_check(world, radius, eye, axes, focal)
    desk = m.geom("desk").id
    supported = (np.abs(world - d.geom_xpos[desk, :2]) + radius <= m.geom_size[desk, :2]).all(1)
    visible = np.zeros(len(world), bool)
    clear = np.ones(len(world), bool)
    hit_id = np.empty(1, dtype=np.int32)
    ray = foot - eye
    depth = np.linalg.norm(ray, axis=1)
    ray /= depth[:, None]
    # Scene H stores all props after the tabletop. Use their enclosing radii to
    # cull distant objects before testing exact point-to-solid distance.
    bounds = (m.geom_rbound[desk+1:] + radius)**2
    center = foot + [0., 0., radius]
    for t in range(len(world)):
        if t == 0 or np.any(mocap[t] != mocap[t-1]):
            d.mocap_pos[0] = mocap[t]
            mj.mj_fwdPosition(m, d)
        hit = mj.mj_ray(m, d, eye[t], ray[t], None, True, -1, hit_id)
        visible[t] = hit_id[0] == desk and abs(hit - depth[t]) < 1.e-5
        diff = center[t] - d.geom_xpos[desk+1:]
        for i in np.flatnonzero(np.einsum("ij,ij->i", diff, diff) < bounds):
            g = desk + 1 + i
            p = diff[i] @ d.geom_xmat[g].reshape(3, 3)
            if distance(m.geom_type[g], m.geom_size[g], p) < radius:
                clear[t] = False
                break
    return xy, dict(desk=supported, frame=framed, ray=visible, props=clear)


def record(stats, masks):
    """Frame zero is included in clip validity and logged separately from steps."""
    safe = np.logical_and.reduce(list(masks.values()))
    stats["clips"] = stats.get("clips", 0) + 1
    stats["unsafe_clips"] = stats.get("unsafe_clips", 0) + int(not safe.all())
    stats["unsafe_starts"] = stats.get("unsafe_starts", 0) + int(not safe[0])
    stats["steps"] = stats.get("steps", 0) + len(safe) - 1
    for key, mask in dict(masks, combined=safe).items():
        name = f"failed_{key}"
        stats[name] = stats.get(name, 0) + int((~mask[1:]).sum())
    return safe


def audit(model, data, template, path, expected_seed, counts):
    with np.load(path, allow_pickle=False) as clip:
        seed = int(clip["seed"])
        if seed != expected_seed or float(clip["radius_m"]) != .025:
            raise ValueError(f"Unexpected simulation schedule for {path}")
        surface, obstacle = sim.layout(model, data, template, seed)
        if (surface, obstacle) != (str(clip["surface"]), str(clip["obstacle"])):
            raise ValueError(f"Scene mismatch for {path}")
        eye, axes, focal = clip["eye"], clip["axes"], float(clip["focal"])
        world, mocap = clip["world"], clip["mocap"]
        camera = eye, axes, focal
        length = body_length(eye[0], axes[0], focal)
        result = dict(length=length)
        for key, diameter, pivot in (("original", .05, 0), ("virtual", length, 0),
                                     ("paired", length, -1)):
            if key == "paired" and int(clip["pair"]) < 0:
                continue
            path_world = world[pivot] + (world - world[pivot]) * (diameter / .05)
            xy, masks = check(model, data, path_world, diameter, camera, mocap)
            safe = record(counts.setdefault(key, {}), masks)
            if key == "original":
                np.testing.assert_allclose(xy, clip["xy"], rtol=0., atol=.0001)
            else:
                result[key] = xy
                result["safe" if key == "virtual" else "paired_safe"] = safe
        return result


def main(out):
    model, data, template = sim.g.sim.renderer()
    report = {}
    for split in SPLITS:
        counts = {}
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(sim.COUNTS[split]):
            name = f"group_{i:04d}.npz"
            values = audit(model, data, template, sim.DEFAULT/split/name,
                           sim.SEEDS[split] + i, counts)
            np.savez_compressed(folder/name, **values)
        report[split] = counts
        print(split, counts, flush=True)
    (out / "clearance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
