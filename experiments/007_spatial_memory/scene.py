"""007-A/C. First-person RGB sequences with separate simulator-only labels.

Use --output for the pilot or --full for the independent curriculum. In 007-C,
train indices 0-127 use slow single-axis motion, 128-255 add mixed six-axis
motion, and 256-511 add occlusion and field-of-view exits. Validation and test
each use 48 ordinary scenes followed by 16 held-out crosshatch surfaces.

Only RGB or its area-resized copy (small) is a sensor observation. Targets
are floating-point pixel centers (xy) and visibility classes (vis) with
0 visible, 1 occluded and 2 off-screen. Pose, ray and anchor metadata are
for simulation checks. Lengths are meters except focal length, in pixels.
"""

import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np


W, H, FPS, FRAMES = 640, 360, 15, 48
KINDS = (
    "translation", "pitch", "approach", "mixed", "occlusion", "out_of_view",
    "occlusion", "mixed", "translation", "pitch", "approach", "mixed",
    "translation", "approach", "occlusion", "out_of_view", "pitch", "mixed",
    "translation", "approach",
)
FIRST_SEED = 70000


def _wood(rng):
    """Irregular planks with grain at several scales and occasional knots."""
    h, w = 768, 1536

    def noise(rows, cols):
        return cv2.resize(rng.standard_normal((rows, cols)).astype('f'), (w, h),
                          interpolation=cv2.INTER_CUBIC)

    y, x = np.indices((h, w), dtype=np.float32)
    phase = y + 5 * noise(6, 8) + 1.2 * noise(28, 25)
    shade = 1 + .045 * noise(400, 40) + .085 * noise(105, 15) + .03 * noise(h, w)
    for _ in range(40):
        cx, cy = rng.uniform([0, 0], [w, h])
        # Bound the exponential to a small patch around this knot.
        patch = np.s_[max(0, int(cy)-40):int(cy)+40, max(0, int(cx)-120):int(cx)+120]
        r = ((x[patch] - cx) / rng.uniform(8, 37)) ** 2 + ((y[patch] - cy) / rng.uniform(3, 12)) ** 2
        knot = np.exp(-r)
        phase[patch] += (y[patch] - cy) * knot
        shade[patch] -= .29 * knot
    shade += .055 * np.sin(phase * 1.2) + .032 * np.sin(phase * .37)
    for row in range(int(rng.integers(30, 130)), h, 130):
        shade[row] *= .78
        shade[row:row + 130] *= rng.uniform(.90, 1.08)
    tint = rng.choice([[197, 151, 104], [175, 122, 88], [209, 177, 130], [145, 108, 82]])
    return cv2.imencode(".png", (shade[..., None] * tint[::-1]).clip(0, 255).astype('uint8'))[1].tobytes()


def _numbers(values):
    return " ".join(f"{v:.7f}" for v in values)


def _model(rng):
    """Build the environment independently of the anchor sampler."""
    dark = (.13, .15, .19)
    ivory = (.94, .91, .81)
    accent = rng.uniform(.13, .73, 3)
    objects = []

    def box(pos, half, color):
        objects.append(f'<geom type="box" pos="{_numbers(pos)}" size="{_numbers(half)}" '
                       f'rgba="{_numbers(color)} 1"/>')

    # Screen, stand and bezel. The display holds two simple windows.
    sx = rng.uniform(-.05, .05)
    box((sx, .43, .008), (.126, .066, .008), dark)
    box((sx, .45, .09), (.024, .025, .09), dark)
    box((sx, .41, .253), (.31, .016, .18), dark)
    box((sx, .393, .26), (.297, .002, .161), (.13, .28, .39))
    for side in (-1, 1):
        box((sx + side * .135, .39, .255), (.119, .002, .12), (.08, .12, .2))
        for row in range(12):
            length = rng.uniform(.025, .093)
            box((sx + side * .135 - .1 + length, .387, .35 - row * .017),
                (length, .001, .002), rng.choice([accent, ivory, (.56, .78, .82)]))

    # Low-profile keyboard and mouse.
    kx = rng.uniform(-.058, .02)
    box((kx, .20, .007), (.181, .066, .007), dark)
    key = rng.choice([(.24, .26, .29), (.81, .81, .78)])
    for row in range(5):
        for col in range(15):
            if row == 0 and 5 <= col <= 9:
                continue
            box((kx + .023 * (col - 7) + .003 * (row % 2), .15 + row * .025, .017),
                (.010, .010, .004), accent if col == 0 and row == 4 else key)
    box((kx, .15, .017), (.055, .010, .004), key)
    objects.append('<geom type="ellipsoid" size=".035 .054 .023" pos=".255 .19 .014" '
                   'rgba=".22 .24 .27 1"/>')
    box((.255, .21, .036), (.003, .012, .002), ivory)

    # Bound notebook, elastic strap, pen, lidded box and label.
    bx = rng.uniform(.42, .49)
    for z in (.002, .029):
        box((bx, .025, z), (.088, .126, .002), accent)
    box((bx, .025, .015), (.086, .123, .012), ivory)
    box((bx + .064, .025, .032), (.005, .126, .001), dark)
    box((bx - .037, .057, .032), (.027, .014, .001), ivory)
    objects.append(f'<geom type="capsule" size=".005" rgba=".13 .15 .19 1" '
                   f'fromto="{bx-.04} -.058 .036 {bx+.02} .067 .036"/>')
    box((-.44, .26, .055), (.11, .105, .055), (.58, .42, .27))
    box((-.44, .26, .115), (.114, .109, .011), (.73, .56, .38))
    box((-.43, .154, .06), (.045, .001, .023), ivory)

    lamp = _numbers([rng.uniform(-.7, .7), -.12, 1.5])
    xml = f"""
    <mujoco>
      <visual>
        <global offwidth="{W}" offheight="{H}"/>
        <quality shadowsize="1024" offsamples="2"/>
        <headlight ambient=".45 .45 .45" diffuse=".17 .17 .17" specular=".06 .06 .06"/>
      </visual>
      <asset>
        <texture name="grain" type="2d" file="wood.png"/>
        <material name="desk" texture="grain" specular=".09"/>
      </asset>
      <worldbody>
        <camera name="eye" fovy="{rng.uniform(49, 54)}"/>
        <light type="spot" pos="{lamp}" dir="0 0 -1" cutoff="60" diffuse=".62 .60 .58"
               specular=".1 .1 .1" castshadow="true"/>
        <geom type="plane" size="3 3 .2" pos="0 0 -.74" rgba=".31 .33 .34 1"/>
        <geom type="box" size="2 .02 1.3" pos="0 .67 .38" rgba=".8 .79 .73 1"/>
        <geom name="desk" type="box" size=".91 .54 .019" pos="0 0 -.019" material="desk"/>
        {''.join(objects)}
        <body name="cup" mocap="true">
          <geom type="cylinder" size=".048 .064" pos="0 0 .064" rgba="{_numbers(rng.uniform(.15,.9,3))} 1"/>
          <geom type="cylinder" size=".049 .003" pos="0 0 .128" rgba=".94 .90 .80 1"/>
          <geom type="cylinder" size=".044 .001" pos="0 0 .131" rgba=".12 .07 .04 1"/>
        </body>
      </worldbody>
    </mujoco>"""
    return mj.MjModel.from_xml_string(xml, assets={"wood.png": _wood(rng)})


def _motion(rng, kind):
    """All lengths are in meters. Camera columns are right, up, and backward."""
    t = np.linspace(0, 1, FRAMES)
    sweep = np.sin(np.pi * t) ** 2
    side = rng.choice([-1, 1])
    start = rng.uniform([-.03, -.64, .575], [.03, -.57, .645])
    pitch = np.arctan2(-start[1] - .055, start[2])
    cup = np.tile([-.418, -.047, 0.], (FRAMES, 1))
    eye = np.tile(start, (FRAMES, 1))
    yaw = np.zeros(FRAMES)
    tilt = np.full(FRAMES, pitch)
    if kind == "translation":
        eye[:, 0] += side * rng.uniform(.16, .215) * sweep
    elif kind == "pitch":
        tilt += side * rng.uniform(.145, .195) * sweep
    elif kind == "approach":
        eye += sweep[:, None] * rng.uniform(.18, .23) * [0, np.sin(pitch), -np.cos(pitch)]
    elif kind == "mixed":
        eye[:, 0] += side * .132 * np.sin(2 * np.pi * t)
        eye[:, 1:] += sweep[:, None] * [.085, -.058]
        tilt += .078 * np.sin(2 * np.pi * t + .3)
        yaw += side * .126 * sweep
    elif kind == "occlusion":
        eye[:, 0] += .075 * side * np.sin(2 * np.pi * t)
        cup[:, 0] += .25 * np.minimum(1., 1.25 * sweep)
    elif kind == "out_of_view":
        yaw += side * 1.06 * sweep
        eye[:, 0] += side * .072 * sweep
    else:
        raise ValueError(kind)
    # A small residual drift prevents a pixel-identical last frame.
    eye += t[:, None] * rng.uniform([-.03, -.018, -.01], [.03, .018, .01])
    for pos, a, b, mug in zip(eye, tilt, yaw, cup):
        right = np.array([np.cos(b), -np.sin(b), 0.])
        back = np.array([-np.sin(b) * np.sin(a), -np.cos(b) * np.sin(a), np.cos(a)])
        yield pos, np.column_stack([right, np.cross(back, right), back]), mug


def _project(points, eye, axes, focal):
    local = (points - eye) @ axes
    depth = -local[:, 2]
    xy = local[:, :2] * [focal, -focal] / depth[:, None] + [(W-1)/2, (H-1)/2]
    return xy, depth


def _clip(seed, kind):
    scene_rng, motion_rng, anchor_rng = [np.random.default_rng(s)
                                         for s in np.random.SeedSequence(seed).spawn(3)]
    m = _model(scene_rng)
    d = mj.MjData(m)
    focal = H / (2 * np.tan(np.deg2rad(m.cam_fovy[0]) / 2))
    anchors = np.array([[-.19, .046, 0], [.17, .046, 0], [-.12, -.21, 0], [.238, -.19, 0]])
    anchors[:, :2] += anchor_rng.uniform([-.034, -.024], [.034, .024], (4, 2))
    rgb = np.empty((FRAMES, H, W, 3), dtype=np.uint8)
    xy = np.empty((FRAMES, 4, 2), dtype=np.float32)
    vis = np.zeros((FRAMES, 4), dtype=np.uint8)
    depths = np.full((3, FRAMES, 4), np.nan, dtype=np.float32)
    target_z, ray_z, pixel_z = depths
    eye = np.empty((FRAMES, 3))
    axes = np.empty((FRAMES, 3, 3))
    cup = np.empty((FRAMES, 3))
    with mj.Renderer(m, H, W) as camera:
        for i, (pos, rotation, mug) in enumerate(_motion(motion_rng, kind)):
            m.cam_pos[0] = pos
            mj.mju_mat2Quat(m.cam_quat[0], rotation.ravel())
            d.mocap_pos[0] = mug
            mj.mj_forward(m, d)
            eye[i], axes[i], cup[i] = d.cam_xpos[0], d.cam_xmat[0].reshape(3, 3), mug
            xy[i], target_z[i] = _project(anchors, eye[i], axes[i], focal)
            camera.update_scene(d, camera="eye")
            rgb[i] = camera.render()
            camera.enable_depth_rendering()
            depth_map = camera.render()
            camera.disable_depth_rendering()
            for j, (u, v) in enumerate(xy[i]):
                if not (0 <= u <= W-1 and 0 <= v <= H-1 and target_z[i,j] > 0):
                    vis[i, j] = 2
                    continue
                # Cast at the exact subpixel coordinate. The depth buffer samples
                # the nearest pixel instead and is retained only as a QA signal.
                vector = anchors[j] - pos
                distance = np.linalg.norm(vector)
                hit = mj.mj_ray(m, d, pos, vector / distance, None, True, -1, None)
                if hit < 0:
                    raise RuntimeError(f"Ray missed the desk in {seed}, frame {i}, anchor {j}")
                vis[i, j] = int(hit < distance - 1e-5)
                ray_z[i, j] = hit * target_z[i, j] / distance
                pixel_z[i, j] = depth_map[round(v), round(u)]
    if np.any(vis[0]) or np.any(vis[-1]) or np.max(np.abs(xy - xy[0])) < 20:
        raise RuntimeError(f"Invalid endpoints or motion in {seed} ({kind})")
    if kind in ("occlusion", "out_of_view"):
        label = 1 if kind == "occlusion" else 2
        if (vis == label).sum(axis=0).max() < 5:
            raise RuntimeError(f"Missing {kind} event in {seed}")
    return dict(rgb=rgb, xy=xy, vis=vis, kind=kind, seed=seed, fps=FPS, anchors=anchors,
                eye=eye, axes=axes, focal=focal, cup=cup, target_z=target_z,
                ray_z=ray_z, pixel_z=pixel_z)


def generate(output_dir: Path):
    """Generate the 20 pilot clips. Refuse to replace an existing clip."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, kind in enumerate(KINDS):
        path = output_dir / f"clip_{i:02d}.npz"
        result = _clip(FIRST_SEED + i, kind)
        with path.open("xb") as stream:
            np.savez(stream, **result)
        print(path.name, kind, np.bincount(result["vis"].ravel(), minlength=3), flush=True)


# 007-C shares the pilot geometry but samples poses, anchor sets and appearance
# independently per clip. No camera trajectory or anchor mask is a model input.
def full_schedule():
    """Yield split, index, seed, motion, slow curriculum flag and material flag."""
    blocks = [
        ("train", 0, (46, 36, 46, 0, 0, 0)),
        ("val", 0, (10, 7, 10, 9, 7, 5)),
        ("val", 48, (3, 2, 3, 4, 3, 1)),
        ("train", 128, (20, 14, 20, 74, 0, 0)),
        ("train", 256, (36, 27, 36, 29, 77, 51)),
        ("test", 0, (10, 7, 10, 9, 7, 5)),
        ("test", 48, (3, 2, 3, 4, 3, 1)),
    ]
    for split, start, counts in blocks:
        seed = {"train": 730000, "val": 740000, "test": 750000}[split] + start
        kinds = np.repeat(KINDS[:6], counts)
        rng = np.random.default_rng(seed + 1000000)
        rng.shuffle(kinds)
        for j, kind in enumerate(kinds):
            slow = start == 0 if split == "train" else kind in KINDS[:3] and rng.random() < .46
            yield split, start + j, seed + j, str(kind), slow, split != "train" and start == 48


def _surface(rng, held_out):
    """Different realizations of grain, flecks and patches. Reserve crosshatch."""
    def field(rows, cols):
        return cv2.resize(rng.standard_normal((rows, cols), dtype=np.float32), (768, 384),
                          interpolation=cv2.INTER_CUBIC)

    if held_out:
        y, x = np.indices((384, 768))
        pitch = int(rng.integers(22, 44))
        pattern = ((x+y) % pitch < 2) | ((x-y) % pitch < 2)
        shade = 1 - .23 * pattern + .06 * field(90, 180)
        tint = rng.choice([[90, 148, 146], [160, 172, 186], [122, 128, 163]])
    else:
        shade = 1 + .1 * field(130, int(rng.integers(12, 120))) + .07 * field(22, 24)
        tint = rng.choice([[181, 127, 86], [162, 136, 106], [202, 172, 134],
                           [123, 119, 113], [134, 99, 74], [201, 191, 174]])
    shade += .08 * field(210, 380) + .06 * field(55, 85)
    table = (shade[..., None] * tint).clip(0, 255).astype(np.uint8)
    return cv2.resize(table, (1536, 768), interpolation=cv2.INTER_LINEAR)


def _layout(m, positions, rng, held_out):
    """Reposition whole object groups relative to the immutable pilot template."""
    m.geom_pos[:] = positions
    x, y, z = positions.T
    world = (m.geom_bodyid == 0) & (z > 0) & (y < .6)
    screen = world & (y > .37)
    notebook = world & (x > .32)
    box = world & (x < -.31)
    keys = world & (y < .30) & (x > -.28) & (x < .22)
    mouse = world & (x == .255)
    m.geom_pos[screen, 0] += rng.uniform(-.08, .08)
    m.geom_pos[keys, :2] += rng.uniform([-.05, -.007], [.022, .064])
    m.geom_pos[mouse, :2] += rng.uniform([-.01, -.012], [.03, .05])
    m.geom_pos[box, :2] += rng.uniform([-.17, -.01], [-.01, .022])
    m.geom_pos[notebook, :2] += rng.uniform([-.003, -.18], [.13, .002])
    side = rng.choice([-1, 1])
    m.geom_pos[world, 0] *= side
    m.geom_rgba[keys & (z > .015), :3] = rng.uniform(.17, .84)
    m.geom_rgba[notebook & ((z < .01) | (z == .029)), :3] = rng.uniform(.1, .8, 3)
    m.geom_rgba[box & (z > .09), :3] = rng.uniform(.28, .87, 3)
    m.geom_rgba[m.body("cup").geomadr[0], :3] = rng.uniform(.12, .94, 3)
    m.light_pos[0] = rng.uniform([-.85, -.55, 1.1], [.85, .45, 1.8])
    m.light_diffuse[0] = rng.uniform(.43, .78) * rng.uniform(.88, 1.10, 3)
    m.cam_fovy[0] = rng.uniform(46, 60)
    m.tex_data[:] = _surface(rng, held_out).ravel()
    return side


def _poses(rng, kind, slow, side):
    t = np.linspace(0, 1, FRAMES)
    phase = t + rng.uniform(-.12, .12) * np.sin(t * np.pi)
    sweep = np.sin(phase * np.pi) ** rng.uniform(1.45, 2.8)
    wave = np.sin(phase * 2 * np.pi)
    direction = rng.choice([-1, 1])
    start = rng.uniform([-.13, -.70, .51], [.13, -.52, .74])
    eye = start + t[:, None] * rng.uniform([-.06, -.04, -.02], [.06, .04, .02])
    pitch = np.arctan2(-start[1] - rng.uniform(.03, .14), start[2])
    tilt = np.full(FRAMES, pitch)
    yaw = np.full(FRAMES, -.72 * start[0] + rng.uniform(-.09, .09))
    roll = np.full(FRAMES, rng.uniform(-.06, .06))
    cup = np.tile([-side * rng.uniform(.36, .53), rng.uniform(-.26, .02), 0.], (FRAMES, 1))
    if kind == "translation":
        eye[:, 0] += direction * (rng.uniform(.09, .16) if slow else rng.uniform(.14, .28)) * sweep
    elif kind == "pitch":
        tilt += direction * (rng.uniform(.09, .15) if slow else rng.uniform(.14, .22)) * sweep
    elif kind == "approach":
        length = rng.uniform(.13, .19) if slow else rng.uniform(.18, .28)
        eye += sweep[:, None] * length * [0, np.sin(pitch), -np.cos(pitch)]
    else:
        eye[:, 0] += direction * rng.uniform(.06, .16) * wave
        eye[:, 1:] += sweep[:, None] * rng.uniform([.03, -.10], [.12, -.025])
        tilt += rng.uniform(-.11, .11) * wave
        yaw += direction * rng.uniform(.06, .20) * sweep
        roll += rng.uniform(-.14, .14) * (wave + .5 * sweep)
        if kind == "occlusion":
            end = side * rng.uniform(-.11, .20)
            cup[:, 0] += (end - cup[0, 0]) * np.minimum(1., rng.uniform(1, 1.25) * sweep)
        if kind == "out_of_view":
            yaw += direction * rng.uniform(.69, .93) * sweep
            eye[:, 0] += direction * .12 * sweep
    right = np.stack([np.cos(yaw), -np.sin(yaw), 0 * yaw], axis=1)
    back = np.stack([-np.sin(yaw)*np.sin(tilt), -np.cos(yaw)*np.sin(tilt), np.cos(tilt)], axis=1)
    right = np.cos(roll[:, None]) * right + np.sin(roll[:, None]) * np.cross(back, right)
    return eye, np.stack([right, np.cross(back, right), back], axis=-1), cup


def _labels(m, d, rng, kind, slow, side, focal):
    """Rejection sample queries on the desk. Scene geometry never uses them."""
    for _ in range(150):
        eye, axes, cup = _poses(rng, kind, slow, side)
        anchors = np.zeros((4, 3))
        anchors[:, :2] = rng.uniform([-.43, -.36], [.43, .105], (4, 2))
        if kind == "occlusion":
            # Sample one query in the back-projection of the cup's path.
            step = rng.integers(14, 33)
            anchors[0, :2] = cup[step, :2] + rng.uniform(.07, .15) * (cup[step,:2] - eye[step,:2])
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
                norm = np.linalg.norm(vec)
                hit = mj.mj_ray(m, d, pos, vec / norm, None, True, -1, None)
                if hit < 0:
                    raise RuntimeError("Expected a desk hit")
                ray_z[i, j] = z[i, j] * hit / norm
                vis[i, j] = hit < norm - 1e-5
        if vis[[0, -1]].any() or (kind != "occlusion" and (vis == 1).any()):
            continue
        if kind == "occlusion" and (vis == 1).sum(axis=0).max() < 5:
            continue
        return dict(anchors=anchors, eye=eye, axes=axes, cup=cup, focal=focal,
                    xy=xy, vis=vis, target_z=z.astype("f"), ray_z=ray_z)
    raise RuntimeError(f"Unable to sample {kind} after 150 trials")


def _full_clip(m, d, camera, positions, seed, kind, slow, held_out):
    scene_rng, motion_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    side = _layout(m, positions, scene_rng, held_out)
    focal = 180 / np.tan(np.deg2rad(m.cam_fovy[0]) / 2)
    result = _labels(m, d, motion_rng, kind, slow, side, focal)
    # Keep a single OpenGL context alive for the whole dataset.
    mj.mjr_uploadTexture(m, camera._mjr_context, 0)
    rgb = np.empty((FRAMES, H, W, 3), dtype=np.uint8)
    small = np.empty((FRAMES, 126, 224, 3), dtype=np.uint8)
    for i in range(FRAMES):
        m.cam_pos[0] = result["eye"][i]
        mj.mju_mat2Quat(m.cam_quat[0], result["axes"][i].ravel())
        d.mocap_pos[0] = result["cup"][i]
        mj.mj_fwdPosition(m, d)
        camera.update_scene(d, camera="eye")
        camera.render(out=rgb[i])
        cv2.resize(rgb[i], (224, 126), dst=small[i], interpolation=cv2.INTER_AREA)
    return dict(**result, rgb=rgb, small=small, seed=seed, kind=kind,
                fps=FPS, held_out=held_out, slow=slow)


def generate_full(output_dir: Path):
    """Atomically publish each completed clip. Resume only compatible files."""
    m = _model(np.random.default_rng(731))
    positions = m.geom_pos.copy()
    m.vis.quality.offsamples = 0
    m.vis.quality.shadowsize = 512
    d = mj.MjData(m)
    with mj.Renderer(m, H, W) as camera:
        for split, index, seed, kind, slow, held_out in full_schedule():
            directory = output_dir / split
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"clip_{index:04d}.npz"
            if path.exists():
                with np.load(path) as prior:
                    if int(prior["seed"]) != seed or str(prior["kind"]) != kind or "small" not in prior.files:
                        raise FileExistsError(path)
                continue
            result = _full_clip(m, d, camera, positions, seed, kind, slow, held_out)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream, **result)
            tmp.rename(path)
            if (index + 1) % 16 == 0 or index == 0:
                print(split, index + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="20 pilot clips")
    mode.add_argument("--full", type=Path, help="512/64/64 curriculum and evaluation clips")
    args = parser.parse_args()
    if args.full:
        generate_full(args.full)
    else:
        generate(args.output)
