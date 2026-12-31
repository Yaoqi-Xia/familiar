"""007-G live simulation with independent camera and body controls on validation scenes."""

import argparse
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from typing import NamedTuple

import cv2
import numpy as np


RUNS = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
ARMS = ("G0", "G1", "G2", "G3", "G4")
HZ = 15
TITLE = f"Familiar  /  007-G  /  Joint motion   [{os.getpid()}]"
INK, WHITE, GRAY = (39, 29, 18), (249, 246, 238), (184, 166, 149)
BLUE, GREEN, GOLD = (255, 180, 68), (164, 229, 84), (71, 193, 255)


class Observation(NamedTuple):
    rgb: np.ndarray
    action: np.ndarray
    contact: np.ndarray
    origin: np.ndarray
    camera: np.ndarray
    blocked: str


def controls(keys, drag):
    """One fixed tick in desk axes, yaw, tilt, sideways and forward translation."""
    body = np.float32([int("D" in keys) - ("A" in keys), int("W" in keys) - ("S" in keys)])
    body /= max(1., np.linalg.norm(body))
    angles = np.array([int("right" in keys) - ("left" in keys),
                       int("up" in keys) - ("down" in keys)]) + np.array(drag) / [12, -12]
    angular = np.deg2rad(np.clip(angles, -1.5, 1.5))
    delta = np.r_[angular, .01 * (int("L" in keys) - ("J" in keys)),
                  .01 * (int("E" in keys) - ("Q" in keys))]
    return body, delta


class Simulation:
    """MuJoCo keeps camera parameters and contact truth behind the observation boundary."""

    def __init__(self, scene, engine, model, data, template, renderer):
        self.scene, self.engine = scene, engine
        self.m, self.d, self.template, self.renderer = model, data, template, renderer

    def reset(self, path):
        with np.load(path) as f:
            seed = int(f["seed"])
            self.eye = f["eye"][0].astype(float)
            self.axes = f["axes"][0].astype(float)
            self.angles = f["angles"][0].astype(float)
            self.focal = float(f["focal"])
            self.start = f["world"][0].astype(float)
            self.period = len(f["actions"])
            click = f["xy"][0, 0]
        self.scene.layout(self.m, self.d, self.template, seed)
        self.engine.mjr_uploadTexture(self.m, self.renderer._mjr_context, 0)
        self.effects = self.scene.sensor_effects(seed)
        self.tick = 0
        self.offset = np.zeros(4)
        self.world = self.start.copy()
        self.pose(self.offset)
        first = self.observe(np.zeros(2, dtype="f"), "")
        np.testing.assert_allclose(first.contact, click, rtol=0., atol=.001)
        return first

    def pose(self, offset):
        eye = self.eye + self.axes[:, 0]*offset[2] - self.axes[:, 2]*offset[3]
        angles = self.angles + np.r_[offset[:2], 0.]
        axes = self.scene.camera_axes(*angles)
        self.scene.pose_camera(self.m, self.d, eye, axes)
        self.current = eye, axes

    def safe(self, world):
        return self.scene.valid_pose(self.m, self.d, *self.current, self.focal, world)

    def step(self, control):
        action, delta = control
        action = action.copy()
        blocked = []
        if np.any(delta):
            bounds = np.array([np.deg2rad(20), np.deg2rad(12), .15, .15])
            candidate = np.clip(self.offset + delta, -bounds, bounds)
            self.pose(candidate)
            if self.safe(self.world) and self.safe(self.start):
                if np.array_equal(candidate, self.offset):
                    blocked.append("VIEW")
                self.offset = candidate
            else:
                self.pose(self.offset)
                blocked.append("VIEW")
        target = self.world + .01 * action.astype(float)
        if np.any(action) and not self.safe(target):
            action.fill(0)
            blocked.append("BODY")
        else:
            self.world = target
        self.tick += 1
        return self.observe(action, "+".join(blocked))

    def observe(self, action, blocked):
        H = self.scene.matrices(*self.current, self.focal)
        points = np.column_stack(([self.world, self.start], np.ones(2))) @ H.T
        contact, origin = (points[:, :2] / points[:, 2:]).astype("f")
        self.renderer.update_scene(self.d, camera="eye")
        rgb = self.renderer.render()
        self.scene.apply_sensor(rgb, self.effects, self.tick % (self.period+1), self.period)
        return Observation(rgb, action, contact, origin, self.offset.copy(), blocked)


def render_worker(pipe):
    """Keep the OpenGL context in its own process, separate from the model runtime."""
    try:
        import mujoco as mj
        if __package__:
            from . import scene_g
        else:
            import scene_g
        cv2.setNumThreads(1)
        m, d, template = scene_g.sim.renderer()
        with mj.Renderer(m, 360, 640) as renderer:
            sim = Simulation(scene_g, mj, m, d, template, renderer)
            while True:
                request = pipe.recv()
                if request is None:
                    break
                kind, data = request
                pipe.send(sim.reset(data) if kind == "reset" else sim.step(data))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class Renderer:
    def __enter__(self):
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=render_worker, args=(child,), daemon=True)
        self.process.start()
        child.close()
        return self

    def __exit__(self, *exc):
        try:
            self.pipe.send(None)
        except (OSError, EOFError):
            pass
        self.pipe.close()
        self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()

    def __call__(self, kind, data):
        try:
            self.pipe.send((kind, data))
            if not self.pipe.poll(45.):
                raise TimeoutError(f"MuJoCo timed out during {kind}")
            result = self.pipe.recv()
        except (OSError, EOFError) as e:
            raise RuntimeError(f"MuJoCo closed during {kind}") from e
        if isinstance(result, str):
            raise RuntimeError(f"MuJoCo failed during {kind}\n{result}")
        return result


class Demo:
    def __init__(self, renderer, player, path):
        self.render = renderer
        self.player = player
        self.reset(path)

    def reset(self, path):
        self.scene = path.stem[-4:]
        self.ticks = 0
        self.obs = self.render("reset", path)
        self.point = self.obs.contact.copy()
        self.anchor = self.point.copy()
        self.confidence = None
        self.player.reset(self.obs.rgb.copy(), self.point.copy())

    def step(self, control):
        self.obs = self.render("step", control)
        t = time.perf_counter()
        self.point, self.anchor, self.confidence = self.player.step(self.obs.rgb.copy(), self.obs.action.copy())
        self.ticks += 1
        return time.perf_counter() - t


def marker(view, position, color):
    """Small shaded display proxy whose foot is the predicted point."""
    x, y = position
    for r, c in ((16, INK), (15, color)):
        cv2.circle(view, (x, y-16), r, c, -1, cv2.LINE_AA)
    cv2.circle(view, (x-4, y-22), 5, tuple((v+255)//2 for v in color), -1, cv2.LINE_AA)
    cv2.circle(view, position, 4, INK, -1, cv2.LINE_AA)
    cv2.circle(view, position, 2, WHITE, -1, cv2.LINE_AA)


def frame(demo, arm, state, truth=True, anchor=True, prediction=True):
    """Compose overlays only after the model has consumed the clean observation."""
    image = np.full((706, 960, 3), INK, np.uint8)
    view = image[58:598]
    cv2.resize(cv2.cvtColor(demo.obs.rgb, cv2.COLOR_RGB2BGR), (960, 540), dst=view)

    def label(x, y, text, color=WHITE, size=.51):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def location(point):
        return tuple(np.rint(1.5 * np.asarray(point)).astype(int).tolist())

    def visible(point):
        return np.isfinite(point).all() and (point >= 0).all() and (point < [640, 360]).all()

    if anchor and visible(demo.anchor):
        cv2.drawMarker(view, location(demo.anchor), INK, cv2.MARKER_DIAMOND, 24, 5, cv2.LINE_AA)
        cv2.drawMarker(view, location(demo.anchor), GOLD, cv2.MARKER_DIAMOND, 24, 2, cv2.LINE_AA)
    if prediction and visible(demo.point):
        marker(view, location(demo.point), BLUE)
    if truth:
        for color, weight in ((INK, 5), (GREEN, 2)):
            cv2.circle(view, location(demo.obs.contact), 9, color, weight, cv2.LINE_AA)
        if anchor:
            cv2.drawMarker(view, location(demo.obs.origin), GREEN, cv2.MARKER_CROSS, 12, 2)
    label(18, 36, f"007-G  /  {arm}", WHITE, .68)
    label(189, 35, f"VAL {demo.scene}     {demo.ticks / HZ:5.1f} s", GRAY)
    label(392, 35, state, GOLD if state != "RUNNING" else GREEN)
    score = " --" if demo.confidence is None else f"{demo.confidence:.0%}"
    source = "Anchor score" if arm in ARMS[:2] else "Confidence"
    label(566, 35, f"{source}   {score}", GRAY)
    error = np.linalg.norm(demo.point - demo.obs.contact)
    label(752, 35, f"Error   {error:.2f} px" if visible(demo.point) else "Outside view", WHITE, .62)
    label(18, 625, "WASD   Move       Arrows / drag   Look       Q E   Back / forward       J L   Strafe", WHITE, .55)
    label(18, 657, "0-4   Model       R   Reset       N   New desk       Space   Pause       Esc   Exit", GRAY)
    for x, key, name, on, color in ((18, "P", "Body", prediction, BLUE), (196, "H", "Anchor", anchor, GOLD),
                                    (397, "T", "Truth", truth, GREEN)):
        label(x, 688, f"{key}   {name}    {'ON' if on else 'OFF'}", color if on else GRAY)
    label(652, 688, "Native pixels     640 x 360     /     15 Hz", GRAY, .46)
    return image


def scripted(demo, arm):
    """Unthrottled scripted replay includes IPC, rendering, inference and overlay composition."""
    errors, anchor_errors, inference, elapsed = [], [], [], []
    blocked_body = blocked_view = moving_body = moving_view = 0
    route = (("S", "right"), ("A", "E"), ("D", "left"), ("W", "Q"),
             ("S", "J"), ("W", "L"), ("A", "S", "up"), ("W", "D", "down"),
             ("S",), ("W",), ("E",), ("Q",))
    for leg, keys in enumerate(route):
        for _ in range(8):
            start = time.perf_counter()
            drag = (6 if leg == 8 else -6 if leg == 9 else 0, 0)
            previous = demo.obs.camera.copy()
            inference.append(demo.step(controls(keys, drag)))
            frame(demo, arm, "REPLAY")
            elapsed.append(time.perf_counter() - start)
            errors.append(float(np.linalg.norm(demo.point - demo.obs.contact)))
            anchor_errors.append(float(np.linalg.norm(demo.anchor - demo.obs.origin)))
            blocked_body += "BODY" in demo.obs.blocked
            blocked_view += "VIEW" in demo.obs.blocked
            moving_body += int(np.any(demo.obs.action))
            moving_view += int(np.any(previous != demo.obs.camera))
    return dict(arm=arm, validation_scene=demo.scene, steps=demo.ticks,
                moving_body=moving_body, moving_camera=moving_view,
                blocked_body=blocked_body, blocked_camera=blocked_view,
                mean_px=float(np.mean(errors)), p95_px=float(np.percentile(errors, 95)), final_px=errors[-1],
                anchor_mean_px=float(np.mean(anchor_errors)), warmup_steps=8,
                inference_fps=float(1 / np.mean(inference[8:])), headless_fps=float(1 / np.mean(elapsed[8:])))


def keyboard():
    api = ctypes.WinDLL("user32")
    api.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    api.FindWindowW.restype = api.GetForegroundWindow.restype = ctypes.c_void_p
    hwnd = api.FindWindowW(None, TITLE)
    if not hwnd:
        raise RuntimeError("OpenCV Win32 window not found")
    codes = {ord(key): key for key in "WASDQEJLRN01234TPH"}
    codes.update({27: "escape", 32: "pause", 37: "left", 38: "up", 39: "right", 40: "down"})

    def read():
        if api.GetForegroundWindow() != hwnd:
            return None
        return {key for code, key in codes.items() if api.GetAsyncKeyState(code) & 0x8000}

    return read


class Drag:
    def __init__(self):
        self.clear()

    def clear(self):
        self.last = None
        self.delta = np.zeros(2)

    def event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.last = np.array([x, y])
        elif event == cv2.EVENT_MOUSEMOVE and self.last is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            here = np.array([x, y])
            self.delta += here - self.last
            self.last = here
        elif event == cv2.EVENT_LBUTTONUP:
            self.last = None

    def pop(self):
        value, self.delta = self.delta, np.zeros(2)
        return value


def interact(renderer, paths, index, out, arm, player_factory):
    demo = Demo(renderer, player_factory(out, arm), paths[index])
    paused, previous, deadline = False, None, 0.
    layers = {"T": True, "H": True, "P": True}
    drag = Drag()
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(TITLE, frame(demo, arm, "READY"))
        cv2.setMouseCallback(TITLE, drag.event)
        read = keyboard()
        while True:
            cv2.waitKey(4)
            try:
                if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            keys = read()
            if keys is None or (previous is None and keys):
                previous = None
                drag.clear()
                cv2.imshow(TITLE, frame(demo, arm, "UNFOCUSED" if keys is None else "RELEASE KEYS", *layers.values()))
                time.sleep(1 / HZ)
                continue
            pressed = keys - (previous or set())
            previous = keys
            if "escape" in pressed:
                break
            if "pause" in pressed:
                paused = not paused
            for key in layers:
                if key in pressed:
                    layers[key] = not layers[key]
            selection = next((a for a in ARMS if a[1] in pressed), None)
            if selection or pressed.intersection("RN"):
                if selection:
                    arm = selection
                    demo.player = player_factory(out, arm)
                if "N" in pressed:
                    index = (index + 1) % len(paths)
                demo.reset(paths[index])
                drag.clear()
            now = time.monotonic()
            if now < deadline:
                continue
            deadline = (now if now - deadline >= 1 / HZ else deadline) + 1 / HZ
            control = controls(keys, drag.pop())
            if not paused and (demo.ticks or any(np.any(v) for v in control)):
                demo.step(control)
            status = "BLOCKED " + demo.obs.blocked if demo.obs.blocked else "RUNNING"
            state = "PAUSED" if paused else "READY" if not demo.ticks else status
            cv2.imshow(TITLE, frame(demo, arm, state, *layers.values()))
    finally:
        cv2.destroyAllWindows()


def scenes(data):
    paths = sorted((data / "val").glob("group_[0-9][0-9][0-9][0-9].npz"))
    if not paths:
        raise FileNotFoundError(f"No 007-G validation scenes at {data / 'val'}")
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUNS / "joint_20261227")
    p.add_argument("--data", type=Path, default=RUNS / "data_g")
    p.add_argument("--scene", type=int, default=0)
    p.add_argument("--arm", choices=ARMS, help="Default is the locked validation winner.")
    p.add_argument("--headless", action="store_true", help="Run a 96-step scripted camera and body test.")
    args = p.parse_args()
    paths = scenes(args.data)
    scene = args.data / "val" / f"group_{args.scene:04d}.npz"
    if scene not in paths:
        p.error(f"Missing validation scene {scene}")
    arm = args.arm or json.loads((args.out / "locked.json").read_text(encoding="utf-8"))["winner"]
    from joint_g import Player

    with Renderer() as renderer:
        if args.headless:
            result = scripted(Demo(renderer, Player(args.out, arm), scene), arm)
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            interact(renderer, paths, paths.index(scene), args.out, arm, Player)


if __name__ == "__main__":
    main()
