"""007-C2 synthetic data. Run in a fresh interpreter before importing torch.

The extra training clips and the diverse evaluation set share a sampler.
The other two evaluation sets use 007-C's original renderer and differ only
in the desk material. Simulator labels never enter the color images.
"""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np

if __package__:
    from . import scene
else:
    import scene


KINDS = scene.KINDS[:6]
SURFACES = ("wood", "low_texture", "solid", "dots", "plastic", "frosted", "stone", "stripes")
OBSTACLES = ("mug", "bottle", "carton", "tin", "case")
N = scene.FRAMES


def schedule(group):
    """Return (index, seed, kind, slow) in archive order, independent of rendering."""
    start = {"train": 810000, "test": 820000, "paired": 820000, "diverse": 830000}[group]
    counts = (160, 160, 160, 160, 435, 461) if group == "train" else (8, 8, 8, 8, 16, 16)
    rng = np.random.default_rng([start, 712])
    motions = rng.permutation(np.repeat(KINDS, counts))
    for index, kind in enumerate(motions):
        slow = kind in KINDS[:3] and rng.random() < .46
        yield index, start + index, str(kind), slow


def _surface(rng, name):
    """Color textures for an opaque plane. Frosted is a glossy, tinted proxy."""
    h, w = 384, 768

    def field(rows, cols):
        noise = rng.standard_normal((rows, cols), dtype=np.float32)
        return cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)

    y, x = np.ogrid[:h, :w]
    color = rng.uniform(90, 227, 3)
    specular, shininess = .065, .22
    if name == "wood":
        color = rng.uniform(125, 225) * np.array([1, .78, .56])
        grain = y + 4 * field(8, 9) + 1.6 * field(21, 23)
        shade = 1 + .07 * np.sin(grain * 1.27) + .095 * field(105, 12) + .042 * field(280, 90)
    elif name == "low_texture":
        shade = 1 + .018 * field(7, 13) + .009 * field(200, 320)
    elif name == "solid":
        shade = np.ones((h, w), np.float32)
    elif name == "dots":
        period = rng.integers(12, 37)
        squared = (x % period - period / 2)**2 + (y % period - period / 2)**2
        shade = 1 - rng.uniform(.12, .34) * (squared < (.2 * period)**2)
    elif name == "plastic":
        shade = 1 + .044 * field(h, w) + .021 * field(15, 26)
        specular, shininess = .38, .65
    elif name == "frosted":
        color = rng.uniform(90, 183) * np.array([.77, .98, 1.])
        shade = 1 + .05 * field(4, 6) + .02 * field(245, 480)
        specular, shininess = .74, .32
    elif name == "stone":
        color = rng.uniform(85, 192) * rng.uniform(.9, 1.1, 3)
        shade = 1 + .14 * field(18, 29) + .09 * field(140, 255) + .15 * field(h, w)
    elif name == "stripes":
        # Axis-aligned only. The paired diagonal crosshatch stays reserved.
        axis = x if rng.random() < .5 else y
        shade = 1 + .15 * np.sin(axis / rng.uniform(1.9, 5.5)) + .03 * field(28, 74)
    else:
        raise ValueError(name)
    image = np.clip(shade[..., None] * color, 0, 255).astype("uint8")
    return cv2.resize(image, (1536, 768)), specular, shininess


def _obstacle(m, rng, name):
    """Use the three geoms of the movable body for one opaque rigid object."""
    b, c = mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_CYLINDER
    color = rng.uniform(.09, .9, 3)
    trim = rng.uniform(.65, .98, 3)
    first = m.body("cup").geomadr[0]
    radius = rng.uniform(.032, .067)

    def layer(index, shape, base, height, tint, scale=1.):
        g = first + index
        width = radius * scale
        m.geom_type[g] = shape
        m.geom_pos[g] = (0, 0, base + height / 2)
        m.geom_size[g] = (width, height/2, 0) if shape == c else (width, .77*width, height/2)
        m.geom_rgba[g, :3] = tint
        # The compiled template's original cylinder can be smaller than this
        # instance. Keep the broad-phase sphere conservative for ray tests.
        m.geom_rbound[g] = np.linalg.norm(m.geom_size[g])
        return base + height

    if name == "mug":
        body = layer(0, c, 0, rng.uniform(.075, .153), color)
        rim = layer(1, c, body, .005, trim, 1.01)
        return layer(2, c, rim, .001, (.12, .07, .04), .89)
    if name == "bottle":
        body = layer(0, c, 0, rng.uniform(.098, .17), color, .77)
        neck = layer(1, c, body, .027, color*.85, .42)
        return layer(2, c, neck, .017, trim, .48)
    if name == "carton":
        body = layer(0, b, 0, rng.uniform(.083, .181), color, 1.2)
        lid = layer(1, b, body, .016, trim, 1.25)
        return layer(2, b, lid, .001, color, .55)
    if name in ("tin", "case"):
        shape = c if name == "tin" else b
        body = layer(0, shape, 0, rng.uniform(.035, .081), color, 1.44)
        band = layer(1, shape, body, .007, trim, 1.46)
        return layer(2, shape, band, .013, color*.72, 1.45)
    raise ValueError(name)


def _arrange(m, template, rng, surface, obstacle):
    """Move whole groups using the immutable geometry of the 007-C template."""
    m.geom_pos[:] = template
    x, y, z = template.T
    world = (m.geom_bodyid == 0) & (z > 0) & (y < .6)
    monitor = world & (y > .37)
    keys = world & (y < .30) & (x > -.28) & (x < .22)
    mouse = world & (x == .255)
    book = world & (x > .32)
    box = world & (x < -.31)

    def move(group, target_x, target_y, keep):
        center = template[group, :2].mean(axis=0)
        m.geom_pos[group, :2] += [target_x, target_y] - center
        if rng.random() > keep:
            m.geom_pos[group, 2] -= 2.

    side = rng.choice([-1, 1])
    move(monitor, rng.uniform(-.21, .21), .422, .83)
    move(keys, rng.uniform(-.12, .045), rng.uniform(.19, .276), .83)
    move(mouse, rng.uniform(.283, .339), rng.uniform(.158, .27), .76)
    move(book, rng.uniform(.43, .65), rng.uniform(-.31, -.042), .87)
    move(box, rng.uniform(-.69, -.45), rng.uniform(.225, .345), .82)
    m.geom_pos[world, 0] *= side
    m.geom_rgba[keys & (z > .015), :3] = rng.uniform(.12, .88)
    m.geom_rgba[book & ((z < .01) | (z == .029)), :3] = rng.uniform(.1, .9, 3)
    m.geom_rgba[box & (z > .09), :3] = rng.uniform(.25, .9, 3)
    m.light_pos[0] = rng.uniform([-1., -.76, 1.05], [1., .54, 1.93])
    m.light_diffuse[0] = rng.uniform(.34, .92) * rng.uniform(.82, 1.13, 3)
    m.light_castshadow[0] = rng.random() < .82
    m.cam_fovy[0] = rng.uniform(44, 64)
    pixels, m.mat_specular[0], m.mat_shininess[0] = _surface(rng, surface)
    m.tex_data[:] = pixels.ravel()
    return side, _obstacle(m, rng, obstacle)


def _pulse(rng, pause):
    """A smooth round trip with variable onset, dwell time and return speed."""
    t = np.linspace(0, 1, N)
    mid = rng.uniform(.385, .615)
    start, end = rng.uniform(0, .09), rng.uniform(.91, 1)
    dwell = rng.uniform(0, pause)
    x = np.minimum((t-start)/(mid-dwell/2-start), (end-t)/(end-mid-dwell/2))
    x = np.clip(x, 0., 1.)
    return x*x*(3 - 2*x)


def _poses(rng, kind, slow, side):
    t = np.linspace(0, 1, N)
    sweep = _pulse(rng, .22 if kind == "out_of_view" else .09)
    wave = np.sin(2*np.pi*t) * rng.choice([-1, 1])
    sign = rng.choice([-1, 1])
    start = rng.uniform([-.2, -.76, .48], [.2, -.5, .81])
    eye = start + t[:, None] * rng.uniform([-.085, -.055, -.03], [.085, .055, .03])
    pitch = np.arctan2(-start[1] - rng.uniform(.03, .18), start[2])
    tilt = pitch + rng.uniform(-.017, .017) * wave
    yaw = -.8 * start[0] + rng.uniform(-.12, .12) + rng.uniform(-.02, .02) * t
    roll = rng.uniform(-.08, .08) + rng.uniform(-.025, .025) * wave
    cup = np.tile([-side*rng.uniform(.4, .65), rng.uniform(-.32, -.05), 0.], (N, 1))
    if kind == "translation":
        eye[:, 0] += sign * rng.uniform(.12, .31) * (.65 if slow else 1.) * sweep
    elif kind == "pitch":
        tilt += sign * rng.uniform(.12, .25) * (.65 if slow else 1.) * sweep
    elif kind == "approach":
        amount = rng.uniform(.15, .31) * (.7 if slow else 1.)
        eye += sweep[:, None] * amount * [0, np.sin(pitch), -np.cos(pitch)]
    else:
        eye[:, 0] += rng.uniform(.055, .19) * wave
        eye[:, 1:] += sweep[:, None] * rng.uniform([-.06, -.105], [.15, .061])
        tilt += rng.uniform(-.13, .13) * wave
        yaw += sign * rng.uniform(.04, .19) * sweep
        roll += rng.uniform(-.17, .17) * (wave + .45*sweep)
        if kind == "occlusion":
            stop = [side*rng.uniform(-.15, .20), rng.uniform(-.29, .0), 0.]
            cup += _pulse(rng, .42)[:, None] * (stop - cup[0])
        if kind == "out_of_view":
            if rng.random() < .64:
                yaw += sign * rng.uniform(.61, .97) * sweep
                eye[:, 0] += sign * rng.uniform(.08, .18) * sweep
            else:
                tilt += sign * rng.uniform(.34, .57) * sweep
    right = np.stack([np.cos(yaw), -np.sin(yaw), 0*yaw], axis=1)
    back = np.stack([-np.sin(yaw)*np.sin(tilt), -np.cos(yaw)*np.sin(tilt), np.cos(tilt)], axis=1)
    right = np.cos(roll[:, None])*right + np.sin(roll[:, None])*np.cross(back, right)
    return eye, np.stack([right, np.cross(back, right), back], axis=-1), cup


def _labels(m, d, rng, kind, slow, side, height):
    """Only the visibility of these unrendered points affects rejection sampling."""
    focal = 180 / np.tan(np.deg2rad(m.cam_fovy[0])/2)
    for _ in range(400):
        eye, axes, cup = _poses(rng, kind, slow, side)
        anchors = np.zeros((4, 3))
        anchors[:, :2] = rng.uniform([-.49, -.36], [.49, .11], (4, 2))
        if kind == "occlusion":
            step = rng.integers(13, 35)
            # Place a query behind the projected silhouette, without moving
            # the obstacle in response to any of the sampled anchor points.
            z = height * rng.uniform(.25, .78)
            delta = cup[step, :2] - eye[step, :2]
            anchors[0, :2] = cup[step, :2] + delta * z / (eye[step, 2]-z)
            anchors[0, :2] += rng.uniform(-.016, .016, 2)
            rng.shuffle(anchors)
        local = (anchors[None] - eye[:, None]) @ axes
        z = -local[..., 2]
        if z.min() < .23:
            continue
        xy = (local[..., :2] * [focal, -focal] / z[..., None] + [319.5, 179.5]).astype("f")
        if (xy[[0, -1]] < 12).any() or (xy[[0, -1]] > [627, 347]).any():
            continue
        pairs = np.triu_indices(4, 1)
        separation = np.linalg.norm(xy[0, pairs[0]] - xy[0, pairs[1]], axis=1)
        if separation.min() < 45 or separation.max() < 145 or np.ptp(xy, axis=0).max() < 17:
            continue
        outside = ((xy < 0) | (xy > [639, 359])).any(axis=-1)
        if kind == "out_of_view":
            if outside.sum(axis=0).max() < 5:
                continue
        elif outside.any():
            continue
        vis = (2 * outside).astype(np.uint8)
        ray_z = np.full(z.shape, np.nan, dtype="f")
        for i, pos in enumerate(eye):
            d.mocap_pos[0] = cup[i]
            mj.mj_fwdPosition(m, d)
            for j in range(4):
                if outside[i, j]:
                    continue
                vec = anchors[j] - pos
                distance = np.linalg.norm(vec)
                hit = mj.mj_ray(m, d, pos, vec / distance, None, True, -1, None)
                if hit < 0:
                    raise RuntimeError("Expected a desk hit")
                ray_z[i, j] = z[i, j] * hit / distance
                vis[i, j] = hit < distance - 1e-5
        if vis[[0, -1]].any() or (kind != "occlusion" and (vis == 1).any()):
            continue
        if kind == "occlusion" and (vis == 1).sum(axis=0).max() < 5:
            continue
        return dict(anchors=anchors, eye=eye, axes=axes, cup=cup, focal=focal,
                    xy=xy, vis=vis, target_z=z.astype("f"), ray_z=ray_z)
    raise RuntimeError(f"Unable to sample {kind} after 400 attempts")


def _camera_effects(rng):
    """Prepare a temporally varying exposure LUT and zero-mean sensor noise."""
    gamma = rng.uniform(.85, 1.22)
    gain = rng.uniform(.84, 1.12) * rng.uniform(.92, 1.08, 3)
    exposure = 1 + rng.uniform(-.115, .115) * np.sin(np.linspace(0, 2*np.pi, N))
    base = 255 * np.linspace(0, 1, 256) ** gamma
    lut = (exposure[:, None, None] * base[None, :, None] * gain).clip(0, 255).astype("uint8")
    std = rng.uniform(.3, 5.7)
    noise = rng.normal(size=256)
    noise = np.rint(std * (noise - noise.mean())).astype("int16")
    blur = rng.uniform(.35, .94) if rng.random() < .47 else 0.
    return lut, noise, std, blur


def _expanded(m, d, camera, template, seed, kind, slow):
    layout, motion, sensor = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    surface = str(layout.choice(SURFACES))
    obstacle = str(layout.choice(OBSTACLES))
    side, height = _arrange(m, template, layout, surface, obstacle)
    result = _labels(m, d, motion, kind, slow, side, height)
    mj.mjr_uploadTexture(m, camera._mjr_context, 0)
    lut, noise, std, blur = _camera_effects(sensor)
    rgb = np.empty((N, 360, 640, 3), dtype=np.uint8)
    small = np.empty((N, 126, 224, 3), dtype=np.uint8)
    for i, image in enumerate(rgb):
        m.cam_pos[0] = result["eye"][i]
        mj.mju_mat2Quat(m.cam_quat[0], result["axes"][i].ravel())
        d.mocap_pos[0] = result["cup"][i]
        mj.mj_fwdPosition(m, d)
        camera.update_scene(d, camera="eye")
        camera.render(out=image)
        if blur:
            cv2.GaussianBlur(image, (3, 3), blur, dst=image)
        cv2.LUT(image, lut[i, None], dst=image)
        samples = sensor.integers(0, 256, image.shape[:2], dtype=np.uint8)
        readout = cv2.LUT(samples, noise)
        cv2.add(image, cv2.merge([readout]*3), dst=image, dtype=cv2.CV_8U)
        cv2.resize(image, (224, 126), dst=small[i], interpolation=cv2.INTER_AREA)
    return dict(**result, rgb=rgb, small=small, seed=seed, kind=kind,
                fps=scene.FPS, held_out=False, slow=slow, surface=surface,
                obstacle=obstacle, noise_std=std, blur=blur)


def _save(path, record):
    """Publish only complete archives. Existing clips remain immutable."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **record)
    tmp.rename(path)


def renderer():
    m = scene._model(np.random.default_rng(731))
    m.vis.quality.offsamples = 0
    m.vis.quality.shadowsize = 512
    return m, mj.MjData(m), m.geom_pos.copy()


def generate(output: Path):
    """Render serially on one OpenGL context at a time. Resume missing clips."""
    start = perf_counter()
    for group in ("train", "test", "diverse"):
        paired = group == "test"
        folders = [group, "paired"] if paired else [group]
        for folder in folders:
            (output / folder).mkdir(parents=True, exist_ok=True)
        m, d, template = renderer()
        with mj.Renderer(m, 360, 640) as camera:
            for index, seed, kind, slow in schedule(group):
                paths = [output / folder / f"clip_{index:04d}.npz" for folder in folders]
                if all(p.exists() for p in paths):
                    continue
                if paired:
                    # Verify label equality before publication. No evaluation
                    # files are read, including on a resumed generation run.
                    records = [scene._full_clip(m, d, camera, template, seed, kind, slow, hold)
                               for hold in (False, True)]
                    for key in records[0].keys() - {"rgb", "small", "held_out"}:
                        np.testing.assert_array_equal(records[0][key], records[1][key])
                else:
                    records = [_expanded(m, d, camera, template, seed, kind, slow)]
                for path, record in zip(paths, records):
                    if not path.exists():
                        _save(path, record)
                if index == 0 or (index+1) % 32 == 0:
                    print("+".join(folders), index+1, "elapsed s", round(perf_counter()-start, 1),
                          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    cv2.setNumThreads(1)
    generate(parser.parse_args().output)
