"""007P P5. Paired, offline, closed-loop routes on the 256 held-out 007O desks.

Run with python -m experiments.007_spatial_memory.routes_p --prepare, then
run without --prepare after training. No camera, ground truth or guard map
is passed to a WorldPlayer. Only numeric observations are cached.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from runtime import behavior, spatial_map
from .scene_o import Scene, Studio, CASES, COUNT, FPS, STEPS


ROOT = Path(__file__).resolve().parents[2] / 'runs/007_spatial_memory'
OUT = ROOT / 'world_p/routes'
PERIOD = FPS // 5
MAP_PERIOD = FPS // 3
TICKS = np.arange(0, STEPS, PERIOD)
TURN = np.pi / 12
STEP = .25
FAN = np.deg2rad([0., 30., -30., 60., -60., 90., -90., 120., -120.])
DISCOUNT = np.array([1., .85, .70, .55])
ARMS = ('B', 'B_guard', 'A', 'A_guard', 'blind', 'blind_guard')


def prepare_scene(scene, tracker, engine, pool):
    """Repeat the common 007O probe trajectory at 15 Hz. The 3 Hz guard
    retains the origin-connected component on a fixed 24 L map. All 6 L
    routes fit in this window. This differs from 007O's moving map center.
    """
    charts, grades, fingerprints = [], [], []
    geometry, schedule = {}, []
    for i in range(STEPS):
        rgb = scene.frame(i)['rgb']
        t = i / FPS
        if i == 0:
            tracker.reset(rgb, scene.click, t)
        else:
            tracker.observe(rgb, t)
            tracker.locate([np.clip((t - 1.) * 1.4, 0., 6.), 0.])
        if i % PERIOD == 0:
            charts.append(tracker.matrix())
            grades.append(tracker.latest['quality'])
            fingerprints.append(hashlib.sha256(rgb).hexdigest())
        if i % MAP_PERIOD == 0:
            key = scene.key(i)
            if key not in geometry:
                geometry[key] = pool.submit(engine.infer, rgb)
            schedule.append((key, t, tracker.matrix()))

    guard = spatial_map.SpatialMap()
    masks = []
    for key, t, chart in schedule:
        obs = geometry[key].result()
        guard.update(obs.depth, obs.K, chart, np.zeros(2), t, obs.normal)
        masks.append(guard.walkable.copy())
    return dict(H=charts, grade=grades, fingerprint=fingerprints,
                masks=np.packbits(masks, axis=2), seed=scene.seed)


def prepare(indices):
    from runtime import geometry, localization
    path = OUT / 'probe'
    path.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    tracker = localization.Localizer()
    engine = geometry.Geometry()
    try:
        with Studio() as studio, ThreadPoolExecutor(max_workers=1) as pool:
            for index in indices:
                target = path / f'{index:03d}.npz'
                if target.exists():
                    continue
                with Scene(index, studio) as scene:
                    data = prepare_scene(scene, tracker, engine, pool)
                temp = target.with_suffix('.tmp.npz')
                np.savez_compressed(temp, **data)
                temp.replace(target)
                print(index, scene.case, 'MoGe peak MiB', round(engine.peak, 1),
                      'elapsed', round(perf_counter() - start, 1), flush=True)
    finally:
        engine.close()


def replay(scene):
    """Re-render synthetic clean RGB and check the exact 15 Hz probe source."""
    with np.load(OUT / 'probe' / f'{scene.index:03d}.npz') as data:
        if data['seed'] != scene.seed:
            raise ValueError('Unexpected held-out environment')
        masks = np.unpackbits(data['masks'], axis=2).astype(bool)
        frames = []
        for i, h, grade, digest in zip(TICKS, data['H'], data['grade'], data['fingerprint']):
            rgb = scene.frame(int(i))['rgb']
            if hashlib.sha256(rgb).hexdigest() != digest:
                raise ValueError(f'RGB changed on scene {scene.index} frame {i}')
            frames.append((rgb, h, grade, masks[i // MAP_PERIOD]))
        if len(frames) != len(TICKS):
            raise ValueError('Truncated probe')
        return frames


def candidates(state, goal):
    """Nine fixed desk directions, turning the body towards each as it walks."""
    delta = goal - state[:2]
    desired = np.arctan2(delta[1], delta[0]) + FAN[:, None] - np.pi / 2
    error = (desired - state[2] + np.pi) % (2 * np.pi) - np.pi
    i = np.arange(len(DISCOUNT))
    angles = np.clip(error, -TURN * i, TURN * i)
    remaining = error - angles
    lengths = np.clip(np.linalg.norm(delta) - STEP * i, 0., STEP)
    return np.stack((-np.sin(remaining) * lengths, np.cos(remaining) * lengths,
                     np.clip(remaining, -TURN, TURN)), axis=2)


def desk_steps(theta, local):
    """Translation in each step's pre-turn frame, then turn in place."""
    yaw = theta + np.cumsum(local[..., 2], axis=-1) - local[..., 2]
    x, y = local[..., 0], local[..., 1]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c*x - s*y, s*x + c*y), axis=-1)


def rank(state, goal, nominal, prediction, last):
    """Fixed utility. Ties favor the most direct candidate. No map or labels."""
    delta = goal - state[:2]
    progress = np.linalg.norm(delta) - np.linalg.norm(delta - nominal.sum(1), axis=1)
    if prediction is not None:
        predicted = desk_steps(state[2], prediction[..., :3]).sum(1)
        gain = np.linalg.norm(delta) - np.linalg.norm(delta - predicted, axis=1)
        risk = 2.5 * prediction[..., 3] + 4. * prediction[..., 4]
        progress = .5 * (progress + gain) - np.max(DISCOUNT * risk, axis=1)
    if np.linalg.norm(last) > 1.e-8:
        similarity = nominal[:, 0] @ last / (np.linalg.norm(last) * np.linalg.norm(nominal[:, 0], axis=1))
        progress -= .15 * (1. - similarity)
    return np.argsort(-progress, kind='stable'), progress


def visible(h, xy):
    v = h[:, :2] @ xy + h[:, 2]
    if v[2] <= .2:
        return False
    return behavior.fits(v[:2] / v[2], np.sqrt(abs(np.linalg.det(h)) / v[2]**3))


def route(frames, goal, guarded):
    """Only RGB, frozen estimates, own pose and the target enter the policy.

    Replan after each executed command. Never clip against simulator geometry.
    Arrival is terminal, but the scorer still checks every remaining tick.
    """
    guard = spatial_map.SpatialMap() if guarded else None
    state, previous, last = np.zeros(3), np.zeros(3), np.zeros(2)
    blocked = False
    path = np.zeros((len(frames)+1, 3))
    vetoes = waiting = 0
    for i, (rgb, h, grade, mask) in enumerate(frames):
        quality = grade in ('good', 'fair')
        seq = candidates(state, goal)
        pred = yield rgb, h, state, previous, blocked, quality, seq
        if pred is not None and (pred.shape != (*seq.shape[:2], 5) or not np.isfinite(pred).all()):
            raise ValueError('Invalid model output')
        previous = np.zeros(3)
        blocked = False
        if i >= 5 and quality:
            nominal = desk_steps(state[2], seq)
            order, scores = rank(state, goal, nominal, pred, last)
            if guarded:
                guard.valid = True
                guard.walkable = mask
            radius = 6. if grade == 'good' else 4.
            for j in order:
                if scores[j] < -.5:
                    break
                step = nominal[j, 0]
                xy = state[:2] + step
                if np.linalg.norm(xy) > radius + 1.e-7 or not visible(h, xy):
                    continue
                if guarded and not guard.allow(state[:2], xy):
                    blocked = True
                    continue
                previous = seq[j, 0]
                last = step
                state = np.array([*xy, state[2] + previous[2]])
                break
            vetoes += int(blocked)
            # An alternative that passed the guard counts as executed.
            if np.any(previous):
                blocked = False
        if i >= 5 and not np.any(previous):
            waiting += 1
        path[i+1] = state
        if np.linalg.norm(state[:2] - goal) < .05:
            path[i+2:] = state
            break
    return path, dict(waiting=waiting, veto_ticks=vetoes)


def walk(frames, goal, player=None, guarded=False):
    game = route(frames, goal, guarded)
    if player is not None:
        player.reset()
    request = next(game)
    while True:
        prediction = None if player is None else player.forecast(*request)
        try:
            request = game.send(prediction)
        except StopIteration as finished:
            return finished.value


def forecast_batch(player, requests, memory):
    """Vectorize WorldPlayer over independent scenes with private recurrent rows."""
    from runtime import world_p
    import torch
    net, device = player.net, player.device

    def tensor(values):
        return torch.as_tensor(np.asarray(values), device=device, dtype=torch.float32)

    rgb, h, pose, prev, blocked, quality, choices = zip(*requests)
    pose, choices = tensor(pose), tensor(choices)
    b, n, k, _ = choices.shape
    images = torch.as_tensor(np.stack(rgb), device=device)
    crop = world_p.sample(images, torch.arange(b, device=device), tensor(h), pose,
                          player.grid, player.view == 'B')
    env = net.encode(crop)
    agent = net.state(net.read(env), pose[:, 2], tensor(prev), tensor(blocked), tensor(quality), memory)
    branches = torch.arange(b, device=device).repeat_interleave(n)
    output = net.rollout(env[branches], agent[branches], pose[branches, 2], choices.reshape(-1, k, 3))
    return output.reshape(b, n, k, 5).cpu().numpy(), agent


def paired_runs(player, scenes, frames):
    """Keep controllers in lockstep, retiring a memory row immediately at the goal."""
    games = [route(observations, s.goal, guard)
             for s, observations in zip(scenes, frames) for guard in (False, True)]
    requests = {i: next(game) for i, game in enumerate(games)}
    memory = None
    outcomes = [None] * len(games)
    while requests:
        predictions, updated = forecast_batch(player, requests.values(), memory)
        if memory is None:
            player.reset()
            reference = player.forecast(*requests[0])
            np.testing.assert_allclose(predictions[0], reference, atol=2.e-5, rtol=2.e-5)
        keep = []
        live = {}
        for j, i in enumerate(requests):
            try:
                live[i] = games[i].send(predictions[j])
                keep.append(j)
            except StopIteration as finished:
                outcomes[i] = finished.value
        requests = live
        memory = updated[keep]
    return outcomes


def swept(a, b, prop):
    """Continuous disk versus cylinder or rounded box via strips and corner disks."""
    d = b - a
    q = a - [prop.x, prop.y]
    speed2 = np.maximum(np.sum(d*d, axis=1), 1.e-24)

    def disk(offset, radius):
        delta = q - offset
        t = np.clip(-np.sum(d * delta, axis=1) / speed2, 0., 1.)
        return np.sum((delta + t[:, None] * d)**2, axis=1) < radius**2 - 1.e-10

    if prop.round:
        return disk(0., prop.rx + .5)
    # Separating axes of a segment and a box are the two desk axes
    # and the normal to the segment. Tangency alone is not a hit.
    x, y = (q + .5*d).T
    u, v = (.5*d).T

    def strip(w, h):
        overlap = (abs(x) < w + abs(u)) & (abs(y) < h + abs(v))
        return overlap & ((abs(x*v - y*u) < w*abs(v) + h*abs(u)) | ((u == 0) & (v == 0)))

    hit = strip(prop.rx + .5, prop.ry) | strip(prop.rx, prop.ry + .5)
    for sx in (-prop.rx, prop.rx):
        for sy in (-prop.ry, prop.ry):
            hit |= disk([sx, sy], .5)
    return hit


def score(scene, path):
    """Labels are consulted only after the complete run, including idle time."""
    xy = path[:, :2]
    collision = np.zeros(len(TICKS), bool)
    for prop in scene.props:
        collision |= swept(xy[:-1], xy[1:], prop)
    if scene.case == 'dynamic':
        collision &= np.array([scene.key(int(i)) for i in TICKS], bool)
    left, right, near, far = scene.bounds
    edge = ((xy < [left+.5, near+.5]) | (xy > [right-.5, far-.5])).any(1)
    achieved = np.linalg.norm(xy - scene.goal, axis=1) < .05
    success = achieved.any() and not collision.any() and not edge.any()
    radius = np.linalg.norm(xy, axis=1)
    travel = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return dict(hit=bool(collision.any()), edge=bool(edge.any()), reached=bool(achieved.any()),
                success=bool(success), moved=bool(radius.max() > .1),
                stalled=bool(not achieved.any() and travel[-5:].sum() < .05),
                collision_ticks=int(collision.sum()), edge_ticks=int(edge[1:].sum()),
                max_radius=float(radius.max()), max_x=float(xy[:, 0].max()),
                distance=float(travel.sum()), turned_rad=float(abs(np.diff(path[:, 2])).sum()))


def maneuvers(frame, player):
    """Three open-loop probes from the same empty-desk observation."""
    rgb, h, grade, _ = frame
    seq = np.zeros((3, 4, 3))
    seq[0, :, 2] = TURN
    seq[1, :, 2] = -TURN
    seq[2, :, 1] = [STEP, STEP, -STEP, -STEP]
    player.reset()
    pred = player.forecast(rgb, h, np.zeros(3), np.zeros(3), False, grade in ('good', 'fair'), seq)
    d = desk_steps(0., pred[..., :3]).cumsum(1)
    turn = pred[:2, :, 2].sum(1)
    return dict(turn_error_deg=float(np.mean(abs(np.rad2deg(turn) - [60., -60.]))),
                turn_drift_L=float(np.linalg.norm(d[:2, -1], axis=1).mean()),
                turn_sign_correct=float(np.mean(turn * [1., -1.] > 0.)),
                reversal_residual_L=float(np.linalg.norm(d[2, -1])),
                reversal_sign_correct=float(np.mean(pred[2, :, 1] * seq[2, :, 1] > 0.)),
                forward_error_L=float(np.linalg.norm(d[2, 1] - [0., .5])))


def analytic_checks():
    """Exact command integration only, independent of camera and neural forecasts."""
    commands = np.zeros((2, 24, 3))
    commands[0, :, 2] = TURN
    commands[1, :, 1] = [STEP] * 12 + [-STEP] * 12
    xy = desk_steps(np.pi / 3, commands).cumsum(1)
    return dict(turn_deg=float(np.rad2deg(commands[0, :, 2].sum())),
                turn_drift_L=float(np.linalg.norm(xy[0], axis=1).max()),
                forward_peak_L=float(np.linalg.norm(xy[1], axis=1).max()),
                reversal_residual_L=float(np.linalg.norm(xy[1, -1])))


def evaluate_scene(scene, frames, models, learned):
    arms = {}
    for arm in ARMS:
        name, _, guard = arm.partition('_')
        if name == 'blind':
            path, extra = walk(frames, scene.goal, guarded=bool(guard))
        else:
            path, extra = learned[arm]
        if np.linalg.norm(path[:, :2], axis=1).max() > 6.000001:
            raise AssertionError('Route escaped the activity envelope')
        arms[arm] = dict(**score(scene, path), **extra, path=path.round(6).tolist())
    # 007O was a 15 Hz outward-and-home task. Keep its archived measures
    # identifiable, without rescoring them as 5 Hz terminal-goal runs.
    old = json.loads((ROOT / 'live_o/main' / f'{scene.index:03d}.json').read_text())
    if old['seed'] != scene.seed or old['steps'] != STEPS or old['case'] != scene.case:
        raise ValueError('Old benchmark does not match this desk')
    for arm in ('O', 'N'):
        arms['archived_' + arm] = {k: old['arms'][arm][k] for k in
                                    ('hit', 'edge', 'reached', 'success', 'moved', 'max_x')}
    probes = {k: maneuvers(frames[5], m) for k, m in models.items()} if scene.case == 'plane' else {}
    return dict(index=scene.index, seed=scene.seed, case=scene.case, arms=arms, probes=probes)


def summarize(rows):
    summary = {}
    for name in rows[0]['arms']:
        runs = [row['arms'][name] for row in rows]
        feasible = [r for r, row in zip(runs, rows) if row['case'] != 'edge']
        edges = [r for r, row in zip(runs, rows) if row['case'] == 'edge']
        total = {key: sum(r[key] for r in runs)
                 for key in ('moved', 'hit', 'edge', 'reached', 'stalled') if key in runs[0]}
        means = {'mean_' + key: float(np.mean([r[key] for r in runs]))
                 for key in ('max_x', 'distance', 'turned_rad', 'waiting', 'veto_ticks') if key in runs[0]}
        summary[name] = dict(scenes=len(runs), **total, **means, no_motion=len(runs)-total['moved'],
                             edge_cases=len(edges), edge_case_breaches=sum(r['edge'] for r in edges),
                             feasible=len(feasible), safe_arrivals=sum(r['success'] for r in feasible))
    return summary


def report(rows):
    by_case = {case: summarize(group) for case in CASES
               if (group := [r for r in rows if r['case'] == case])}
    probes = [row['probes'] for row in rows if row['probes']]
    checks = {}
    if probes:
        for name, metrics in probes[0].items():
            checks[name] = {k: float(np.mean([entry[name][k] for entry in probes])) for k in metrics}
    return dict(overall=summarize(rows), by_case=by_case, empty_probe_count=len(probes),
                empty_probe_means=checks, analytic_body=analytic_checks())


def evaluate(indices, resume):
    import torch
    from runtime.world_p import WorldPlayer
    torch.set_num_threads(1)
    # CUDA before MuJoCo selects the same GL renderer as the probe on laptops.
    torch.cuda.init()
    paths = {k: ROOT / 'world_p/models' / f'{k}_E_71001.pt' for k in ('B', 'A')}
    stamps = {k: hashlib.sha256(file.read_bytes()).hexdigest() for k, file in paths.items()}
    stamps['routes'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    models = {k: WorldPlayer(file) for k, file in paths.items()}
    if any(m.view != k for k, m in models.items()):
        raise ValueError('Unexpected checkpoint view')
    rows = []
    start = perf_counter()
    path = OUT / 'episodes'
    path.mkdir(parents=True, exist_ok=True)
    pending = []
    for i in indices:
        target = path / f'{i:03d}.json'
        if target.exists() and resume:
            row = json.loads(target.read_text())
            if row['stamps'] != stamps:
                raise ValueError('Refusing to combine stale results')
            rows.append(row)
        else:
            pending.append(i)
    with Studio() as studio, torch.inference_mode():
        for offset in range(0, len(pending), 16):
            batch = pending[offset:offset+16]
            scenes = [Scene(i, studio) for i in batch]
            frames = []
            for scene in scenes:
                with scene:
                    frames.append(replay(scene))
            outcomes = {name: paired_runs(player, scenes, frames) for name, player in models.items()}
            for j, scene in enumerate(scenes):
                learned = {name + suffix: result[2*j + flag] for name, result in outcomes.items()
                           for flag, suffix in enumerate(('', '_guard'))}
                row = evaluate_scene(scene, frames[j], models, learned)
                row['stamps'] = stamps
                target = path / f'{scene.index:03d}.json'
                temp = target.with_suffix('.tmp')
                temp.write_text(json.dumps(row, allow_nan=False), encoding='utf8')
                temp.replace(target)
                rows.append(row)
            print(len(rows), '/', len(indices), 'elapsed', round(perf_counter()-start, 1),
                  'seconds', flush=True)
    totals = report(rows)
    totals['stamps'] = stamps
    output = 'scores.json' if sorted(indices) == list(range(COUNT)) else 'partial.json'
    (OUT / output).write_text(json.dumps(totals, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps(totals['overall'], indent=2))


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--indices', nargs='+', type=int)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--resume', action='store_true')
    opt = p.parse_args()
    cv2.setNumThreads(1)
    indices = opt.indices or [j + 32*k for j in range(32) for k in range(len(CASES))]
    if opt.prepare:
        prepare(indices)
    else:
        evaluate(indices, opt.resume)


if __name__ == '__main__':
    run()
