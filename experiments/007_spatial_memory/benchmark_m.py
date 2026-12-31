"""007-M. Single-stream timings from in-memory RGB through CPU contact positions."""
import argparse
import gc
import json
from time import perf_counter

import cv2
import numpy as np
import torch

if __package__:
    from . import agent_h, body_f, encode_h, runtime_h, scale_i as geo, tracks_h, vision_g
else:
    import agent_h, body_f, encode_h, runtime_h, scale_i as geo, tracks_h, vision_g


OUT = tracks_h.ROOT / 'local_m'
ARMS = ('P1', 'M0', 'D')
LOCAL = ('C', 'D')
WARMUP = 32
# First validation example of each of the eight scene_h.SHORT categories.
CLIPS = (0, 8, 13, 16, 18, 21, 24, 29)


def count(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def sizes(encoder, head, active_head, matcher=None):
    """Separate actual inference paths from unused heads loaded by standard restorers."""
    c = encoder.net
    vision = count(c.encoder, c.initializer, encoder.readout)
    local = 0 if matcher is None else count(matcher)
    return dict(active=vision+active_head+local, vision=vision, h3=active_head, e3=local,
                resident=count(c, encoder.readout, head)+local)


class Control:
    """Original recurrent H3 player with P1's shared body-length adapter."""

    def __init__(self):
        self.player = runtime_h.Player(tracks_h.OUT, 'H3')
        h = self.player.net
        active = count(h) - count(h.latent, h.direct, h.neural)
        self.parameters = sizes(self.player.encoder, h, active)

    def reset(self, rgb, click):
        self.player.reset(rgb, click)
        desc = torch.as_tensor(self.player.desc[None], device=self.player.device)
        m, _ = self.player.net.space.geometry(desc)
        self.factor = geo.DISPLAY / geo.center_scale(m[0].cpu().numpy())

    def step(self, rgb, command_l):
        return self.player.step(rgb, command_l*self.factor)['xy']


class Desk:
    """Only the adjacent LK chart and movements in L persist after initialization."""

    def __init__(self, gray, native, click):
        factor = geo.DISPLAY / geo.center_scale(native)
        self.m = native.astype(float).reshape(2, 3)*factor
        # Keep H3's original inverse-projection guards for extreme placements.
        origin = agent_h.local_position(torch.as_tensor(click, dtype=torch.float32),
                                        torch.as_tensor(native, dtype=torch.float32))
        self.position_l = origin.numpy().astype(float)/factor
        self.prev, self.corners = gray, tracks_h.corners(gray)
        self.chart = tracks_h.IDENT.copy()

    def step(self, gray, command_l):
        delta, good, _ = tracks_h.match(self.prev, gray, self.corners)
        self.prev, self.corners = gray, tracks_h.corners(gray)
        h = delta @ self.chart
        self.chart = h/h[2, 2] if h[2, 2] > .1 else tracks_h.IDENT.copy()
        self.position_l += command_l
        p = self.position_l @ self.m
        first = geo.CENTER + p[:2]/max(.20, 1.+p[2])
        q = self.chart[:, :2] @ first + self.chart[:, 2]
        raw = np.clip(q[:2]/max(.18, q[2]), -1280., 1920.)
        return first, raw, self.chart, int(good.sum())


class Minimal:
    """Calibrate once per clip. C and D also read E3 from prior RGB."""

    def __init__(self, arm):
        if __package__:
            from . import base_m
        else:
            import base_m
        encoder = encode_h.Encoder('cuda')
        calibration = base_m.load(device='cuda')

        def first(image):
            return calibration.geometry(encoder.tensor_features(image)[:, :198])
        self.initialize = runtime_h.Replay(first)
        self.matcher = None
        self.arm = arm
        if arm in LOCAL:
            if __package__:
                from . import match_m
            else:
                import match_m
            self.live = match_m.Live
            self.matcher = match_m.load(device='cuda')
            self.policy = json.loads((OUT/'lock.json').read_text())['policy']
        self.parameters = sizes(encoder, calibration, count(calibration), self.matcher)

    def reset(self, rgb, click):
        native = self.initialize(body_f.resize(rgb)[None])[0].cpu().numpy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.desk = Desk(gray, native, click)
        if self.matcher is not None:
            self.local = self.live(self.matcher, gray, self.policy, arm=self.arm)

    def step(self, rgb, command_l):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        first, raw, chart, support = self.desk.step(gray, command_l)
        if self.matcher is None:
            return raw
        return self.local.step(gray, first, raw, chart, support)


def latency(ms):
    values = np.asarray(ms, float)
    return dict(frames=values.size, seconds=float(values.sum()/1000),
                fps=float(1000/values.mean()), mean_ms=float(values.mean()),
                median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                max_ms=float(values.max()), over_15hz=int((values > 1000/15).sum()))


def replay(player, rgb, click, actions_l, counters=None):
    """All GPU branches return CPU values, synchronizing before each timestamp."""
    output = [click]
    start = perf_counter()
    player.reset(rgb[0], click)
    times = [1000*(perf_counter()-start)]
    for image, command in zip(rgb[1:], actions_l, strict=True):
        start = perf_counter()
        p = player.step(image, command)
        times.append(1000*(perf_counter()-start))
        output.append(np.asarray(p).copy())
        if counters is not None:
            live = player.local
            counters.append((live.calls, live.accepted, live.last_ref))
    path = np.stack(output)
    if path.shape != (len(rgb), 2) or not np.isfinite(path).all():
        raise ValueError('Invalid live contact stream')
    return np.asarray(times), path


def difference(arm, i, path, counters):
    # Read saved estimates only after the current clip finishes.
    folder = OUT if arm in LOCAL else tracks_h.ROOT/'perspective_l'
    key = 'P1_raw' if arm == 'M0' else arm
    changed = 0
    with np.load(tracks_h.path(folder/'pred'/'val', i)) as z:
        expected = z[key]
        if counters is not None:
            _, accepted, refs = np.asarray(counters).T
            live = np.where(np.diff(accepted, prepend=0), refs, -1)
            saved = np.where(z[arm+'_accept'], z[arm+'_ref'], -1)
            changed = int(np.sum(live != saved))
    if expected.shape != path.shape or not np.isfinite(expected).all():
        raise ValueError(f'Invalid archived {arm} path on val {i}')
    return geo.norm(path[1:]-expected[1:]), changed


@torch.inference_mode()
def measure(arm):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    player = Control() if arm == 'P1' else Minimal(arm)
    torch.cuda.synchronize()
    load_ms = 1000*(perf_counter()-start)
    times, distances = [], []
    call_counts = []
    accepted = changes = 0
    for i in (WARMUP, *CLIPS):
        with np.load(tracks_h.source('val', i)) as z:
            rgb, click = z['rgb'], z['xy'][0].copy()
            commands = z['actions'].astype(float)/geo.NOMINAL
        counters = [] if arm in LOCAL else None
        durations, path = replay(player, rgb, click, commands, counters)
        del rgb
        if i == WARMUP:
            cold = float(durations[0])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            continue
        times.append(durations)
        distance, changed = difference(arm, i, path, counters)
        distances.append(distance)
        changes += changed
        if arm in LOCAL:
            call_counts.extend(np.diff(np.asarray(counters)[:, 0], prepend=0))
            accepted += int(player.local.accepted)
    ms = np.stack(times)
    diff = np.concatenate(distances)
    by_calls = {str(k):latency(ms[:, 1:].ravel()[np.asarray(call_counts)==k])
                for k in sorted(set(call_counts))}
    return dict(parameters=player.parameters, load_ms=load_ms, cold_placement_ms=cold,
                e3_calls=int(sum(call_counts)), accepted_frames=accepted,
                changed_decisions=changes, latency_by_calls=by_calls,
                placement=latency(ms[:, 0]), full=latency(ms), steps=latency(ms[:, 1:]),
                steady=latency(ms[:, 3:]), baseline_mib=before/2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                offline_delta_px=dict(mean=float(diff.mean()), max=float(diff.max()),
                                      p95=float(np.percentile(diff, 95)),
                                      above_0_05_px=int((diff>.05).sum())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms', nargs='+', choices=('P1', 'M0', *LOCAL), default=ARMS)
    args = p.parse_args()
    vision_g.prepare()
    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires CUDA for the original H3 player.')
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, opencv=cv2.__version__,
                  batch=1, precision='FP32', split='val', clips=CLIPS, warmup=WARMUP,
                  shape=[360, 640, 3], reference_px=geo.DISPLAY,
                  scope='In-memory RGB through CPU xy. Excludes capture, file I/O and rendering.',
                  steady='Excludes placement and first two steps per clip for H3 graph capture.',
                  memory='PyTorch process peaks over measured clips after warm-up, excluding driver.')
    for arm in args.arms:
        report[arm] = measure(arm)
        print(arm, json.dumps(report[arm], allow_nan=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'benchmark' if tuple(args.arms) == ARMS else 'benchmark_'+'_'.join(args.arms)
    (OUT/(name+'.json')).write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
