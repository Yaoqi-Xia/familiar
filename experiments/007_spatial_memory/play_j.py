"""007-J interactive validation. Compare clean RGB, logical body and presentation."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

if __package__:
    from . import play_h, views_j
else:
    import play_h
    import views_j


TITLE = f"Familiar  /  007-J  /  Composite RGB   [{os.getpid()}]"
ARMS = ("A", "B", "C", "D")
INK, WHITE, GRAY = (35, 26, 19), (248, 249, 245), (197, 187, 168)
MINT, GOLD, CORAL = (194, 222, 106), (132, 206, 255), (134, 138, 253)


def frame(demo, arm, state, skin, truth=False):
    """The user tile is synthetic debug art. The two input tiles are undecorated."""
    obs, result = demo.obs, demo.result
    tiles = views_j.views(obs.rgb, arm, result, demo.point, demo.ticks, obs.action, skin)
    out = np.full((632, 1264, 3), INK, np.uint8)

    def text(x, y, s, color=WHITE, size=.51, width=1):
        cv2.putText(out, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, width, cv2.LINE_AA)

    error = float(np.linalg.norm(obs.contact-demo.point))
    model = "Clean RGB" if arm == "A" or result is None else "Composite RGB"
    if result is None:
        status, d = "PLACED", 24.
    else:
        d = result["diameter"]
        status = ("OK" if result["valid"] else "LOST") + f"  {result['confidence']:.0%}"
    text(20, 34, f"FAMILIAR    /    007-J{arm}", WHITE, .63, 2)
    text(325, 34, f"VAL {demo.scene}     {demo.ticks / play_h.HZ:.1f} s", GRAY)
    text(547, 34, state, GOLD)
    text(880, 34, status, MINT if result is None or result["valid"] else CORAL)
    text(1060, 34, f"Error  {error:.2f} px")
    labels = ("01    Camera", f"02    {model}", f"03    {skin}   /   debug skin")
    # Use one crop center for all three views. No labels enter this crop.
    foot = np.asarray(demo.point)
    if result is not None and arm != "A":
        foot = (foot+result["foot"])*.5
    cx, cy = np.rint(np.clip(foot-[0, .6*d], [88, 42], [552, 318])).astype(int)
    for i, (rgb, label, color) in enumerate(zip(tiles, labels, (GRAY, CORAL, MINT))):
        x = 16+i*416
        text(x+4, 77, label, color, .56)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if i == 2 and truth:
            target = tuple(np.rint(obs.contact).astype(int))
            for col, weight in ((INK, 4), (WHITE, 2)):
                cv2.drawMarker(bgr, target, col, cv2.MARKER_CROSS, 16, weight, cv2.LINE_AA)
        cv2.resize(bgr, (400, 225), dst=out[91:316, x:x+400])
        cv2.resize(bgr[cy-42:cy+42, cx-88:cx+88], (400, 190), dst=out[323:513, x:x+400])
    start = "visible" if play_h.visible(obs.origin) else "off screen"
    text(19, 540, f"Initial point {start}", GRAY)
    text(435, 540, "No proxy" if arm == "A" or result is None else f"Diameter  {d:.1f} px", CORAL)
    text(852, 540, f"Foot  ({demo.point[0]:.1f}, {demo.point[1]:.1f})", MINT)
    text(19, 581, "WASD  Move     Arrows / drag  Look     Q E  Back / forward     J K  Strafe     M  Skin     T  Reference     1-4  A/B/C/D")
    text(19, 613, "V  Replay     R  Manual reset     N  Next desk     Space  Pause     Esc  Exit", GRAY)
    return out


def scripted(demo, arm, snapshot=None, skin=views_j.SKINS[0]):
    """One unconstrained validation playback. Include rendering and UI composition."""
    elapsed, infer, error, valid, path, plan = [], [], [], [], [], []
    n = demo.obs.period
    for i in range(n):
        start = time.perf_counter()
        infer.append(demo.step(None))
        image = frame(demo, arm, "REPLAY", skin)
        elapsed.append(time.perf_counter()-start)
        error.append(float(np.linalg.norm(demo.point-demo.obs.contact)))
        valid.append(bool(demo.result["valid"]))
        path.append(demo.point.copy())
        plan.append([*demo.result["foot"], demo.result["diameter"]])
        if snapshot and i == n//2:
            snapshot.parent.mkdir(exist_ok=True, parents=True)
            if not cv2.imwrite(str(snapshot), image):
                raise OSError(f"Cannot write {snapshot}")
    warm = min(8, n-1)
    mean = float(np.mean(elapsed[warm:]))
    summary = dict(arm=arm, scene=demo.scene, skin=skin, steps=n, valid_steps=sum(valid),
                   mean_px=float(np.mean(error)), p95_px=float(np.percentile(error, 95)),
                   final_px=error[-1], warmup_steps=warm, headless_fps=1/mean,
                   headless_mean_ms=mean*1000, headless_p95_ms=float(np.percentile(elapsed[warm:],95)*1000),
                   inference_fps=float(1/np.mean(infer[warm:])))
    return summary, np.asarray(path), np.asarray(plan)


def keyboard():
    api = ctypes.WinDLL("user32")
    api.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    api.FindWindowW.restype = api.GetForegroundWindow.restype = ctypes.c_void_p
    hwnd = api.FindWindowW(None, TITLE)
    if not hwnd:
        raise RuntimeError("OpenCV Win32 window not found")
    codes = {ord(k): k for k in "WASDQEJKRNMTV1234"}
    codes.update({27: "escape", 32: "pause", 37: "left", 38: "up", 39: "right", 40: "down"})

    def read():
        if hwnd == api.GetForegroundWindow():
            return {k for code, k in codes.items() if api.GetAsyncKeyState(code) & 0x8000}
        return None

    return read


def interact(renderer, make, paths, index, arm):
    demo = play_h.Demo(renderer, make(arm), paths[index])
    paused, replay, previous, deadline, skin, truth = False, False, None, 0., 0, False
    drag = play_h.Drag()
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(TITLE, frame(demo, arm, "READY", views_j.SKINS[skin]))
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
                time.sleep(1/play_h.HZ)
                continue
            pressed = keys - (previous or set())
            previous = keys
            if "escape" in pressed:
                break
            if "M" in pressed:
                skin = (skin+1) % len(views_j.SKINS)
            if "T" in pressed:
                truth = not truth
            if "pause" in pressed:
                paused = not paused
            selection = next((a for i, a in enumerate(ARMS, 1) if str(i) in pressed), None)
            if selection or pressed.intersection("RNV"):
                if selection and selection != arm:
                    arm = selection
                    demo.player = make(arm)
                if "N" in pressed:
                    index = (index+1) % len(paths)
                demo.reset(paths[index])
                drag.clear()
                paused, replay = False, "V" in pressed
            now = time.monotonic()
            if now < deadline:
                continue
            deadline = max(now-1/play_h.HZ, deadline)+1/play_h.HZ
            controls = play_h.controls(keys, drag.pop())
            if replay:
                if not paused and demo.ticks < demo.obs.period:
                    demo.step(None)
                status = "REPLAY" if demo.ticks < demo.obs.period else "END   R / V"
            else:
                if not paused and (demo.ticks or any(np.any(v) for v in controls)):
                    demo.step(controls)
                status = "BLOCKED "+demo.obs.blocked if demo.obs.blocked else "LIVE" if demo.ticks else "READY"
            cv2.imshow(TITLE, frame(demo, arm, "PAUSED" if paused else status, views_j.SKINS[skin], truth))
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", default="C", choices=ARMS)
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--frozen", action="store_true", help="Use the unchanged H3 weights.")
    parser.add_argument("--headless", action="store_true", help="Replay all validation actions at full speed.")
    parser.add_argument("--check-skins", action="store_true", help="Run the same scene twice with different skins.")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.headless and any((args.json, args.snapshot, args.check_skins)):
        parser.error("Use --headless for --json, --snapshot and --check-skins")
    paths = play_h.scenes(play_h.RUNS/"data_h")
    if not 0 <= args.scene < len(paths):
        parser.error("Validation scene index out of range")
    if __package__:
        from .runtime_j import Player
    else:
        from runtime_j import Player
    import torch

    def make(arm):
        return Player(arm=arm, frozen=args.frozen)

    cv2.setNumThreads(1)
    with play_h.Renderer() as renderer:
        if not args.headless:
            return interact(renderer, make, paths, args.scene, args.arm)
        demo = play_h.Demo(renderer, make(args.arm), paths[args.scene])
        data, xy, plan = scripted(demo, args.arm, args.snapshot)
        data["frozen"] = args.frozen
        if torch.cuda.is_available():
            data["peak_torch_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
            data["peak_torch_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
        if args.check_skins:
            demo.reset(paths[args.scene])
            _, second, repeated = scripted(demo, args.arm, skin=views_j.SKINS[1])
            data["skin_max_abs_px"] = float(np.abs(second-xy).max())
            data["skin_proxy_max_abs_px"] = float(np.abs(repeated-plan).max())
            data["skin_check"] = max(data["skin_max_abs_px"], data["skin_proxy_max_abs_px"]) < .005
        report = json.dumps(data, indent=2, allow_nan=False)
        if args.json:
            args.json.parent.mkdir(exist_ok=True, parents=True)
            args.json.write_text(report, encoding="utf-8")
        print(report)
        if not data.get("skin_check", True):
            raise RuntimeError("Replayed contacts or rendered geometry disagree across display skins")


if __name__ == "__main__":
    main()
