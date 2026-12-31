"""Steer a simulated 007-F body in validation scenes. No calibration reaches the player."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np


RUNS = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
ARMS = ("F0", "F1", "F2", "F3", "F4")
HZ, STEP, RADIUS = 15, .01, .025
TITLE = f"Familiar    /    007-F    /    Desk controls    [{os.getpid()}]"
INK, WHITE, GRAY = (40, 31, 22), (250, 247, 238), (183, 168, 150)
BLUE, MINT, AMBER = (255, 182, 83), (175, 220, 71), (85, 188, 255)


def direction(keys):
    """Full speed in desk coordinates, including diagonal moves."""
    action = np.float32([("D" in keys) - ("A" in keys), ("W" in keys) - ("S" in keys)])
    return action / max(1, np.linalg.norm(action))


def scenes(data):
    paths = sorted((data / "val").glob("clip_[0-9][0-9][0-9][0-9].npz"))
    if not paths:
        raise FileNotFoundError(f"No 007-F validation clips in {data / 'val'}")
    return paths


def default_arm(out):
    lock = out / "locked.json"
    return json.loads(lock.read_text(encoding="utf-8"))["winner"] if lock.is_file() else "F4"


class Desk:
    """Own the simulator, clean observation and separate diagnostic overlay."""

    def __init__(self, path, player):
        self.name = path.stem[-4:]
        with np.load(path) as clip:
            self.rgb = clip["rgb"]
            self.click = clip["xy"][0].astype(np.float32)
            self.start = clip["world"][0].astype(float)
            self.H = clip["H"].astype(float)
            self.safe = clip["safe_mask"]
        self.background = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)
        self.player = player
        self.reset()

    def reset(self):
        self.world = self.start.copy()
        self.truth = self.project(self.world)
        self.pred = self.click.copy()
        self.ticks = 0
        self.blocked = False
        self.player.reset(self.rgb.copy(), self.click.copy())

    def project(self, point):
        p = self.H @ (*point, 1.)
        return p[:2] / p[2]

    def step(self, keys):
        action = direction(keys)
        target = self.world + STEP * action.astype(float)
        xy = self.project(target)
        x, y = np.rint(xy).astype(int)
        h, w = self.safe.shape
        self.blocked = not (0 <= x < w and 0 <= y < h and self.safe[y, x])
        if self.blocked:
            action.fill(0)
        else:
            self.world, self.truth = target, xy
        # Only the executed action crosses this boundary, including explicit stops.
        self.pred = self.player.step(action)
        self.ticks += 1
        return float(np.linalg.norm(self.pred - self.truth))


def sphere(image, foot, radius, color):
    """Shaded display proxy with the bottom edge at the contact point."""
    px, py = foot
    h, w = image.shape[:2]
    x0, x1 = max(0, px - 2 * radius), min(w, px + 2 * radius)
    y0, y1 = max(0, py - 2 * radius - 1), min(h, py + radius)
    if x0 >= x1 or y0 >= y1:
        return
    patch = image[y0:y1, x0:x1]
    y, x = np.mgrid[y0:y1, x0:x1]
    x, y = (x - px) / radius, (y - py) / radius
    shadow = .52 * np.exp(-1.8 * (x - .13)**2 - 24 * y**2)
    y += 1
    r = np.hypot(x, y)
    alpha = np.clip((1 - r) * radius + .5, 0, 1)
    z = np.sqrt(np.maximum(1 - r*r, 0))
    light = np.maximum(0, .65*z - .55*y - .45*x)
    gloss = 150 * np.maximum(0, .89*z - .38*y - .25*x)**40
    paint = (.44 + .68 * light[..., None]) * color + gloss[..., None]
    patch[:] = np.clip(((1-alpha) * (1-shadow))[..., None] * patch + alpha[..., None] * paint, 0, 255)


def frame(desk, arm, state, truth=True, prediction=True):
    """Display at 1.5x. Keep all reported distances in native 640 x 360 pixels."""
    canvas = np.full((668, 960, 3), INK, np.uint8)
    view = canvas[54:594]
    cv2.resize(desk.background, (960, 540), dst=view, interpolation=cv2.INTER_LINEAR)

    def label(x, y, text, color=WHITE, scale=.55):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    # Estimate the display scale locally at each contact, independent of the other overlay.
    def geometry(xy):
        point = np.linalg.solve(desk.H, (*xy, 1.))
        edge = desk.project(point[:2] / point[2] + [RADIUS, 0])
        radius = int(np.clip(1.5 * np.linalg.norm(edge - xy), 5, 65))
        return tuple(np.rint(1.5 * xy).astype(int).tolist()), radius

    valid = np.isfinite(desk.pred).all() and (desk.pred >= 0).all() and (desk.pred < [640, 360]).all()
    if prediction and valid:
        center, radius = geometry(desk.pred)
        sphere(view, center, radius, BLUE)
        cv2.circle(view, center, 5, INK, -1, cv2.LINE_AA)
        cv2.circle(view, center, 3, WHITE, -1, cv2.LINE_AA)
    if truth:
        center, radius = geometry(desk.truth)
        if not prediction:
            sphere(view, center, radius, MINT)
        else:
            x, y = center
            cv2.circle(view, (x, y-radius), radius, MINT, 1, cv2.LINE_AA)
        for color, width in ((INK, 5), (MINT, 2)):
            cv2.circle(view, center, 9, color, width, cv2.LINE_AA)

    label(18, 34, f"007-F   /   {arm}", WHITE, .65)
    label(190, 33, f"VAL {desk.name}    {desk.ticks / HZ:5.1f} s", GRAY)
    label(444, 33, state, AMBER if state != "RUNNING" else MINT)
    error = np.linalg.norm(desk.pred - desk.truth)
    label(660, 34, f"Contact error   {error:.2f} px" if valid else "Estimate outside view", WHITE, .64)
    label(18, 623, "WASD   Move      R   Reset      N   Next scene      0-4   Model")
    label(18, 651, "SPACE   Pause     ESC   Exit", GRAY)
    label(645, 623, f"P   Prediction   {'ON' if prediction else 'OFF'}", BLUE if prediction else GRAY)
    label(645, 651, f"T   Simulator    {'ON' if truth else 'OFF'}", MINT if truth else GRAY)
    label(344, 651, "Native pixels   /   640 x 360", GRAY)
    return canvas


def scripted(desk, arm):
    """Exercise the same movement and display paths without starting a GUI."""
    errors, blocked = [], 0
    for keys in ("D", "A", "W", "S", "WD", "SA", "", "A", "D", "S", "W", ""):
        for _ in range(8):
            errors.append(desk.step(keys))
            blocked += desk.blocked
    frame(desk, arm, "REPLAY")
    return dict(arm=arm, validation_scene=desk.name, steps=desk.ticks, blocked=blocked,
                mean_px=float(np.mean(errors)), p95_px=float(np.percentile(errors, 95)),
                final_px=errors[-1])


def keyboard():
    """Read held keys only while our Win32 HighGUI window is in front."""
    api = ctypes.WinDLL("user32")
    api.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    api.FindWindowW.restype = api.GetForegroundWindow.restype = ctypes.c_void_p
    hwnd = api.FindWindowW(None, TITLE)
    if not hwnd:
        raise RuntimeError("Could not identify the 007-F window. Use a Win32 build of OpenCV.")
    codes = {ord(k): k for k in "WASDRN01234TP"}
    codes.update({27: "escape", 32: "pause"})

    def read():
        if api.GetForegroundWindow() != hwnd:
            return None
        return {key for code, key in codes.items() if api.GetAsyncKeyState(code) & 0x8000}

    return read


def interact(paths, index, out, arm, player_factory):
    desk = Desk(paths[index], player_factory(out, arm))
    visible_truth = visible_pred = True
    paused = False
    previous = None
    deadline = 0.
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(TITLE, frame(desk, arm, "READY"))
        read = keyboard()
        while True:
            cv2.waitKey(5)
            try:
                if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:  # Some Win32 builds discard the handle on close.
                break
            keys = read()
            if keys is None or (previous is None and keys):
                # Require a release after refocusing to discard other applications' keys.
                previous = None
                state = "UNFOCUSED" if keys is None else "RELEASE KEYS"
                cv2.imshow(TITLE, frame(desk, arm, state, visible_truth, visible_pred))
                time.sleep(1 / HZ)
                continue
            pressed = keys - (previous or set())
            previous = keys
            if "escape" in pressed:
                break
            if "pause" in pressed:
                paused = not paused
            if "T" in pressed:
                visible_truth = not visible_truth
            if "P" in pressed:
                visible_pred = not visible_pred
            selection = next((a for a in ARMS if a[1] in pressed), None)
            if selection:
                arm = selection
                desk = Desk(paths[index], player_factory(out, arm))
            elif "N" in pressed:
                index = (index + 1) % len(paths)
                desk = Desk(paths[index], desk.player)
            elif "R" in pressed:
                desk.reset()

            now = time.monotonic()
            if now < deadline:
                continue
            deadline = (now if now - deadline >= 1 / HZ else deadline) + 1 / HZ
            if not paused and (desk.ticks or keys.intersection("WASD")):
                desk.step(keys)
            state = "BLOCKED" if desk.blocked else "RUNNING"
            if paused or not desk.ticks:
                state = "PAUSED" if paused else "READY"
            cv2.imshow(TITLE, frame(desk, arm, state, visible_truth, visible_pred))
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "body_20261227")
    parser.add_argument("--data", type=Path, default=RUNS / "data_f", help="Dataset root. Uses val only.")
    parser.add_argument("--scene", type=int, default=0, help="Validation clip number")
    parser.add_argument("--arm", choices=ARMS, help="Defaults to the locked validation winner")
    parser.add_argument("--headless", action="store_true", help="Run 96 scripted WASD steps without a window")
    args = parser.parse_args()
    paths = scenes(args.data)
    requested = args.data / "val" / f"clip_{args.scene:04d}.npz"
    if requested not in paths:
        parser.error(f"Missing validation clip {requested}")
    arm = args.arm or default_arm(args.out)
    from body_f import Player

    if args.headless:
        result = scripted(Desk(requested, Player(args.out, arm)), arm)
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        interact(paths, paths.index(requested), args.out, arm, Player)


if __name__ == "__main__":
    main()
