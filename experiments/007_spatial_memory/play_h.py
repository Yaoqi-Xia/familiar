"""007-H. Inspect the local references and erase the original support during live motion."""

import argparse
from collections import deque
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
ARMS = ("H1", "H2", "H3", "H4", "H5i", "H5n")
HZ = 15
TITLE = f"Familiar  /  007-H  /  Spatial memory   [{os.getpid()}]"
INK, WHITE, GRAY = (39, 29, 18), (249, 246, 238), (191, 179, 166)
BLUE, GREEN, GOLD = (255, 180, 68), (126, 248, 121), (71, 193, 255)
MINT, RED = (226, 244, 65), (121, 118, 255)


class Observation(NamedTuple):
    rgb: np.ndarray
    action: np.ndarray
    contact: np.ndarray
    origin: np.ndarray
    period: int
    blocked: str


def controls(keys, drag):
    """Desk axes, yaw, tilt, lateral and forward motion for one simulation tick."""
    body = np.float32([int("D" in keys) - ("A" in keys), int("W" in keys) - ("S" in keys)])
    body /= max(1., np.linalg.norm(body))
    angles = np.array([int("right" in keys) - ("left" in keys),
                       int("up" in keys) - ("down" in keys)]) + np.asarray(drag) / [12, -12]
    angular = np.deg2rad(np.clip(angles, -1.5, 1.5))
    delta = np.r_[angular, .01 * (int("K" in keys) - ("J" in keys)),
                  .01 * (int("E" in keys) - ("Q" in keys))]
    return body, delta


class Simulation:
    """The renderer owns the camera pose and the ground-truth trajectory."""

    def __init__(self, scene, geometry, engine, m, d, template, renderer):
        self.scene, self.geom, self.engine = scene, geometry, engine
        self.m, self.d, self.template, self.renderer = m, d, template, renderer

    def reset(self, path):
        with np.load(path) as f:
            seed = int(f["seed"])
            self.eye, self.axes = f["eye"], f["axes"]
            self.angles = f["angles"][0]
            self.focal = float(f["focal"])
            self.start = f["world"][0].astype(float)
            self.commands, self.prop = f["actions"], f["mocap"]
            click = f["xy"][0]
        self.scene.layout(self.m, self.d, self.template, seed)
        self.engine.mjr_uploadTexture(self.m, self.renderer._mjr_context, 0)
        self.effects = self.geom.sensor_effects(self.scene.layout_seed(seed))
        self.tick = 0
        self.offset = np.zeros(4)
        self.world = self.start.copy()
        self.d.mocap_pos[0] = self.prop[0]
        self.pose(self.eye[0], self.axes[0])
        first = self.observe(np.zeros(2, dtype="f"), "")
        np.testing.assert_allclose(first.contact, click, rtol=0., atol=.001)
        return first

    def pose(self, eye, axes):
        self.geom.pose_camera(self.m, self.d, eye, axes)
        self.current = eye, axes

    def safe(self, world):
        return self.geom.valid_pose(self.m, self.d, *self.current, self.focal, world)

    def step(self, control):
        if control is None:
            # Replay a validation route using only its camera path and executed commands.
            action = self.commands[self.tick]
            self.world += .01 * action.astype(float)
            self.tick += 1
            self.d.mocap_pos[0] = self.prop[self.tick]
            self.pose(self.eye[self.tick], self.axes[self.tick])
            return self.observe(action, "")
        action, delta = control
        action = action.copy()
        blocked = []
        if np.any(delta):
            bounds = np.array([np.deg2rad(50), np.deg2rad(20), .80, .20])
            candidate = np.clip(self.offset + delta, -bounds, bounds)
            eye = self.eye[0] + self.axes[0, :, 0]*candidate[2] - self.axes[0, :, 2]*candidate[3]
            axes = self.geom.camera_axes(*(self.angles + np.r_[candidate[:2], 0.]))
            previous = self.current
            self.pose(eye, axes)
            # The old placement may leave the view. Only the pet has to remain visible.
            if self.safe(self.world) and not np.array_equal(candidate, self.offset):
                self.offset = candidate
            else:
                self.pose(*previous)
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
        H = self.geom.matrices(*self.current, self.focal)
        projected = np.column_stack(([self.world, self.start], np.ones(2))) @ H.T
        contact, origin = (projected[:, :2] / projected[:, 2:]).astype("f")
        if projected[1, 2] <= 0:
            origin[:] = np.nan
        self.renderer.update_scene(self.d, camera="eye")
        rgb = self.renderer.render()
        period = len(self.commands)
        self.geom.apply_sensor(rgb, self.effects, self.tick % (period+1), period)
        return Observation(rgb, action, contact, origin, period, blocked)


def render_worker(pipe):
    """Create the OpenGL context in a separate process from the CUDA runtime."""
    try:
        import mujoco as mj
        if __package__:
            from . import scene_g, scene_h
        else:
            import scene_g
            import scene_h
        cv2.setNumThreads(1)
        m, d, template = scene_g.sim.renderer()
        with mj.Renderer(m, 360, 640) as renderer:
            sim = Simulation(scene_h, scene_g, mj, m, d, template, renderer)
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


def visible(point):
    return bool(np.isfinite(point).all() and (point >= 0).all() and (point <= [639, 359]).all())


class Demo:
    def __init__(self, renderer, player, path):
        self.render, self.player = renderer, player
        self.reset(path)

    def reset(self, path):
        self.scene = path.stem[-4:]
        self.ticks = 0
        self.erased_at = None
        self.obs = self.render("reset", path)
        self.point = self.obs.contact.copy()
        self.trail = deque([self.point], maxlen=HZ*2)
        self.result = None
        self.player.reset(self.obs.rgb.copy(), self.point.copy())

    def erase(self):
        if self.erased_at is None:
            self.player.erase()
            self.erased_at = self.ticks

    def step(self, control):
        self.obs = self.render("step", control)
        t = time.perf_counter()
        self.result = self.player.step(self.obs.rgb.copy(), self.obs.action.copy())
        elapsed = time.perf_counter() - t
        self.point = np.asarray(self.result["xy"]).copy()
        self.trail.append(self.point)
        self.ticks += 1
        return elapsed


def location(point):
    return tuple(np.rint(1.5 * np.asarray(point)).astype(int).tolist())


def marker(view, pos, color):
    x, y = pos
    for r, c in ((16, INK), (15, color)):
        cv2.circle(view, (x, y-16), r, c, -1, cv2.LINE_AA)
    cv2.circle(view, (x-4, y-22), 5, tuple((v+255)//2 for v in color), -1, cv2.LINE_AA)
    cv2.circle(view, pos, 4, INK, -1, cv2.LINE_AA)
    cv2.circle(view, pos, 2, WHITE, -1, cv2.LINE_AA)


def frame(demo, arm, state, memory=True, matched=True, truth=True, path=True):
    """Render all annotations after inference. The trail spans the last two seconds."""
    image = np.full((720, 960, 3), INK, np.uint8)
    view = image[52:592]
    cv2.resize(cv2.cvtColor(demo.obs.rgb, cv2.COLOR_RGB2BGR), (960, 540), dst=view)

    def label(x, y, text, color=WHITE, size=.50):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    result = demo.result
    if result:
        for p, used in zip(result["points"], result["used"], strict=True):
            if not visible(p):
                continue
            if memory:
                for color, width in ((INK, 4), (GOLD, 1)):
                    cv2.drawMarker(view, location(p), color, cv2.MARKER_DIAMOND, 14, width, cv2.LINE_AA)
            if used and matched:
                for color, width in ((INK, 4), (MINT, 2)):
                    cv2.drawMarker(view, location(p), color, cv2.MARKER_CROSS, 11, width, cv2.LINE_AA)
    if path:
        for a, b in zip(demo.trail, list(demo.trail)[1:]):
            if visible(a) and visible(b):
                for color, width in ((INK, 4), (BLUE, 2)):
                    cv2.line(view, location(a), location(b), color, width, cv2.LINE_AA)
    valid = result is None or result["valid"]
    if visible(demo.point):
        marker(view, location(demo.point), BLUE if valid else RED)
    start_in = visible(demo.obs.origin)
    if truth:
        if start_in:
            for color, width in ((INK, 4), (GREEN, 2)):
                cv2.drawMarker(view, location(demo.obs.origin), color, cv2.MARKER_TILTED_CROSS, 16, width)
        for color, weight in ((INK, 5), (GREEN, 2)):
            cv2.circle(view, location(demo.obs.contact), 9, color, weight, cv2.LINE_AA)
    label(16, 33, f"007-H   /   {arm}", WHITE, .65)
    label(188, 32, f"VAL {demo.scene}     {demo.ticks / HZ:5.1f} s", GRAY)
    label(377, 32, state, GOLD if state not in ("LIVE", "REPLAY") else GREEN)
    status = ("TRACK" if valid else "LOST") if result else "PLACED"
    if result and valid and result["confidence"] < .5:
        status = "LOW"
    conf = f"{result['confidence']:.0%}" if result else "--"
    label(600, 32, f"{status}   {conf}", GOLD if status == "LOW" else BLUE if valid else RED)
    error = np.linalg.norm(demo.point - demo.obs.contact)
    label(768, 33, f"Error   {error:.2f} px", WHITE, .56)
    initial = "in view" if start_in else "off screen"
    label(16, 617, f"Start   {initial}", GRAY)
    erased = demo.erased_at is not None
    uses_bank = arm in ("H4", "H5i", "H5n")
    bank_text = (f"B   Cleared at {demo.erased_at}" if erased else "B   Clear bank") if uses_bank else "4   Try long memory"
    label(202, 617, bank_text, RED if uses_bank and erased else WHITE)
    label(397, 617, f"M   Memory  {result['memory'] if result else '--'}", GOLD if memory else GRAY)
    label(600, 617, f"L   Used  {np.count_nonzero(result['used']) if result else '--'}", MINT if matched else GRAY)
    label(765, 617, f"Revisits  {result['revisits'] if result and uses_bank else '--'}", GRAY)
    label(16, 647, "WASD   Move       Arrows / drag   Look       Q E   Back / forward       J K   Strafe")
    label(16, 677, "V   Replay       R   Manual reset       N   New desk       Space   Pause       Esc   Exit")
    label(16, 706, "T   Truth", GREEN if truth else GRAY)
    label(139, 706, "P   Trail", BLUE if path else GRAY)
    label(265, 706, "1-6   H1   H2   H3   H4   H5i   H5n", GRAY)
    label(717, 706, "640 x 360 px    /    15 Hz", GRAY, .46)
    return image


def scripted(demo, arm, keep_start=False, snapshot=None):
    """Unthrottled fresh renders of a validation route, with a mid-route erase intervention."""
    errors, inference, elapsed, valid, outside = [], [], [], [], []
    n = demo.obs.period
    warmup = min(8, n-1)
    for i in range(n):
        start = time.perf_counter()
        if not keep_start and i == n//2:
            demo.erase()
        inference.append(demo.step(None))
        image = frame(demo, arm, "REPLAY")
        elapsed.append(time.perf_counter() - start)
        errors.append(float(np.linalg.norm(demo.point - demo.obs.contact)))
        outside.append(not visible(demo.obs.origin))
        valid.append(bool(demo.result["valid"]))
        if snapshot and i == 3*n//4:
            if not cv2.imwrite(str(snapshot), image):
                raise OSError(f"Could not save {snapshot}")
    return dict(arm=arm, validation_scene=demo.scene, steps=n, erased_after=demo.erased_at,
                offscreen_steps=sum(outside), valid_steps=sum(valid),
                mean_px=float(np.mean(errors)), p95_px=float(np.percentile(errors, 95)),
                offscreen_mean_px=float(np.mean(np.asarray(errors)[outside])) if any(outside) else None,
                final_px=errors[-1], warmup_steps=warmup,
                inference_fps=float(1 / np.mean(inference[warmup:])),
                headless_fps=float(1 / np.mean(elapsed[warmup:])))


def keyboard():
    api = ctypes.WinDLL("user32")
    api.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    api.FindWindowW.restype = api.GetForegroundWindow.restype = ctypes.c_void_p
    hwnd = api.FindWindowW(None, TITLE)
    if not hwnd:
        raise RuntimeError("OpenCV Win32 window not found")
    codes = {ord(key): key for key in "WASDQEJKRN123456MLBTPV"}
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
    paused, replay, previous, deadline = False, False, None, 0.
    layers = {"M": True, "L": True, "T": True, "P": True}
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
            selection = next((a for i, a in enumerate(ARMS, 1) if str(i) in pressed), None)
            if selection or pressed.intersection("RNV"):
                if selection:
                    arm = selection
                    demo.player = player_factory(out, arm)
                if "N" in pressed:
                    index = (index + 1) % len(paths)
                demo.reset(paths[index])
                drag.clear()
                paused, replay = False, "V" in pressed
            if "B" in pressed:
                demo.erase()
            now = time.monotonic()
            if now < deadline:
                continue
            deadline = (now if now - deadline >= 1 / HZ else deadline) + 1 / HZ
            control = controls(keys, drag.pop())
            if replay:
                if not paused and demo.ticks < demo.obs.period:
                    demo.step(None)
                status = "REPLAY" if demo.ticks < demo.obs.period else "END   R / V"
            else:
                if not paused and (demo.ticks or any(np.any(v) for v in control)):
                    demo.step(control)
                status = "BLOCKED " + demo.obs.blocked if demo.obs.blocked else "LIVE" if demo.ticks else "READY"
            cv2.imshow(TITLE, frame(demo, arm, "PAUSED" if paused else status, *layers.values()))
    finally:
        cv2.destroyAllWindows()


def scenes(data):
    paths = sorted((data / "val").glob("group_[0-9][0-9][0-9][0-9].npz"))
    if not paths:
        raise FileNotFoundError(f"No 007-H validation scenes at {data / 'val'}")
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUNS / "memory_20261228")
    p.add_argument("--data", type=Path, default=RUNS / "data_h")
    p.add_argument("--scene", type=int, default=0)
    p.add_argument("--arm", choices=ARMS, help="Default is the locked validation winner.")
    p.add_argument("--headless", action="store_true", help="Replay validation actions and erase halfway.")
    p.add_argument("--keep-start", action="store_true", help="Skip automatic erasure in headless mode.")
    p.add_argument("--snapshot", type=Path, help="Capture one annotated frame of the headless replay.")
    args = p.parse_args()
    if (args.keep_start or args.snapshot) and not args.headless:
        p.error("--keep-start and --snapshot require --headless")
    paths = scenes(args.data)
    scene = args.data / "val" / f"group_{args.scene:04d}.npz"
    if scene not in paths:
        p.error(f"Missing validation scene {scene}")
    arm = args.arm or json.loads((args.out / "locked.json").read_text(encoding="utf-8"))["winner"]
    if __package__:
        from .runtime_h import Player
    else:
        from runtime_h import Player
    with Renderer() as renderer:
        if args.headless:
            demo = Demo(renderer, Player(args.out, arm), scene)
            print(json.dumps(scripted(demo, arm, args.keep_start, args.snapshot), indent=2, allow_nan=False))
        else:
            interact(renderer, paths, paths.index(scene), args.out, arm, Player)


if __name__ == "__main__":
    main()
