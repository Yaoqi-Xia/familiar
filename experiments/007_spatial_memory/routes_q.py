"""007-Q closed-loop benchmark with the frozen 007-P candidate and scoring rules.

Pass --prepare once to render and verify RGB fingerprints and cache aligned
geometry. Each observation comes from exactly the tracker frame at that tick.
The guard retains P's own independently sampled masks for fair comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from . import routes_p as benchmark
from .scene_o import Scene, Studio, COUNT

ROOT = benchmark.ROOT / 'world_q'
OUT = ROOT / 'routes'
BUDGET = int(1.1 * 2**30)
SHAPE = (128, 128, 10)
PROBES = benchmark.OUT / 'probe'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def correspondence(h, fingerprints):
    """One per observation for the frozen encoder, one per chart for fusion."""
    mapping = {}
    rows = []
    for chart, fingerprint in zip(h, fingerprints, strict=True):
        key = (fingerprint, np.asarray(chart, np.float32).tobytes())
        rows.append(mapping.setdefault(key, len(mapping)))
    return np.asarray(rows, np.int32)


def fused(frames, mapping, engine, pack):
    observations = {}
    result = np.empty((int(mapping.max()) + 1, *SHAPE), dtype=np.float16)
    filled = set()
    for (rgb, chart, _, _), slot in zip(frames, mapping, strict=True):
        if slot in filled:
            continue
        key = hashlib.sha256(rgb).digest()
        if key not in observations:
            observations[key] = engine.infer(rgb)
        value = pack(rgb, observations[key], chart.astype(np.float32))
        if value.shape != SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
            raise ValueError('Malformed packed observation')
        result[slot] = value
        filled.add(slot)
    if len(filled) != len(result):
        raise ValueError('Noncontiguous feature indices')
    return result, len(observations)


def cache_scene(scene, engine, pack, feature_hash, path, remaining):
    source = PROBES / f'{scene.index:03d}.npz'
    with np.load(source) as probe:
        mapping = correspondence(probe['H'], probe['fingerprint'])
    expected = int(mapping.max() + 1) * 72 * 128 * 10 * 2
    if expected + 4096 > remaining:
        raise RuntimeError('007-Q route cache exceeded 1.1 GiB')
    with scene:
        frames = benchmark.replay(scene)
        values, images = fused(frames, mapping, engine, pack)
    temp = path.with_suffix('.tmp.npz')
    # Omit the 56 empty letterbox rows. They are restored exactly on replay.
    np.savez(temp, packed=values[:, 28:100], mapping=mapping, source=digest(source),
             fusion=feature_hash, seed=scene.seed, images=images,
             valid=float(values[:, 28:100, :, 9].mean(dtype=np.float64)))
    temp.replace(path)
    return len(values), images


def verify(cache, scene, feature_hash):
    file = PROBES / f'{scene.index:03d}.npz'
    if (cache['seed'] != scene.seed or cache['source'] != digest(file)
            or cache['fusion'] != feature_hash):
        raise ValueError(f'007-Q feature provenance changed for scene {scene.index}')
    return file


def prepare(indices):
    import torch
    from runtime import fusion_q, geometry
    torch.cuda.init()
    folder = OUT / 'features'
    folder.mkdir(parents=True, exist_ok=True)
    feature_hash = digest(fusion_q.__file__)
    used = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    start = perf_counter()
    engine = geometry.Geometry()
    count = images = 0
    try:
        with Studio() as studio:
            for number, index in enumerate(indices, 1):
                scene = Scene(index, studio)
                file = folder / f'{index:03d}.npz'
                if file.exists():
                    with np.load(file) as cache:
                        verify(cache, scene, feature_hash)
                        count += int(cache['mapping'].max()) + 1
                        images += int(cache['images'])
                else:
                    n, m = cache_scene(scene, engine, fusion_q.pack, feature_hash,
                                       file, BUDGET - used)
                    count += n
                    images += m
                    used += file.stat().st_size
                if number == 1 or number % 8 == 0 or number == len(indices):
                    print(number, '/', len(indices), 'features', count, 'RGB', images,
                          'MB', round(used/1e6, 1), 'MoGe peak MiB', round(engine.peak, 1),
                          'seconds', round(perf_counter()-start, 1), flush=True)
    finally:
        engine.close()


def replay(scene, feature_hash):
    with np.load(OUT / 'features' / f'{scene.index:03d}.npz') as cache:
        source = verify(cache, scene, feature_hash)
        mapping = cache['mapping']
        packed = np.pad(cache['packed'], ((0, 0), (28, 28), (0, 0), (0, 0)))
    with np.load(source) as p:
        expected = correspondence(p['H'], p['fingerprint'])
        if (len(mapping) != len(benchmark.TICKS) or not np.array_equal(mapping, expected)
                or packed.shape != (int(mapping.max()) + 1, *SHAPE) or packed.dtype != np.float16):
            raise ValueError('Misaligned 007-Q cache')
        masks = np.unpackbits(p['masks'], axis=2).astype(bool)
        return [(packed[slot], h, grade, masks[t // benchmark.MAP_PERIOD])
                for slot, t, h, grade in zip(mapping, benchmark.TICKS, p['H'], p['grade'], strict=True)]


def paired_runs(player, scenes, frames):
    """One memory row per scene and guard setting. No simulated branch commits."""
    games = [benchmark.route(obs, scene.goal, guard)
             for scene, obs in zip(scenes, frames, strict=True) for guard in (False, True)]
    requests = {i: next(game) for i, game in enumerate(games)}
    memory = None
    outcomes = [None] * len(games)
    while requests:
        args = [np.stack(column) for column in zip(*requests.values(), strict=True)]
        pred, updated = player.batch(*args, old=memory)
        if len(pred) != len(requests) or len(updated) != len(requests):
            raise ValueError('Prediction batch did not preserve route identities')
        if memory is None:
            player.reset()
            single = player.forecast(*requests[0])
            # Distinct cuDNN convolution plans for one versus many scenes can
            # amplify roundoff over four imagined steps. Log the measured delta.
            error = float(np.max(np.abs(pred[0] - single)))
            print('Max branch discrepancy vs single inference', error, flush=True)
            np.testing.assert_allclose(pred[0], single, atol=5.e-4, rtol=0.)
        live = {}
        keep = []
        for j, i in enumerate(requests):
            try:
                live[i] = games[i].send(pred[j])
                keep.append(j)
            except StopIteration as done:
                outcomes[i] = done.value
        requests = live
        memory = updated[keep] if keep else None
    return outcomes


def annotate(scene, outcome):
    path, extra = outcome
    delta = np.diff(path, axis=0)
    if (path.shape != (len(benchmark.TICKS) + 1, 3) or not np.isfinite(path).all()
            or np.linalg.norm(path[:, :2], axis=1).max() > 6.000001
            or np.linalg.norm(delta[:, :2], axis=1).max() > benchmark.STEP + 1.e-6
            or abs(delta[:, 2]).max() > benchmark.TURN + 1.e-6 or path[:6].any()):
        raise ValueError('Invalid route dynamics')
    return dict(**benchmark.score(scene, path), **extra, path=path.round(6).tolist())


def controls(scene, frames, versions):
    """Check that replaying the two prediction-off controllers exactly matches P."""
    old = json.loads((benchmark.OUT / 'episodes' / f'{scene.index:03d}.json').read_text())
    if (old['seed'] != scene.seed or old['case'] != scene.case
            or old['stamps']['B'] != versions['P_B'] or old['stamps']['routes'] != versions['policy']):
        raise ValueError('Archived 007-P route is not a matched control')
    arms = {}
    for suffix in ('', '_guard'):
        arms['P_B' + suffix] = old['arms']['B' + suffix]
        result = benchmark.walk(frames, scene.goal, guarded=bool(suffix))
        key = 'blind' + suffix
        arms[key] = annotate(scene, result)
        if arms[key] != old['arms'][key]:
            raise ValueError(f'Unmatched prediction-off control {scene.index} {key}')
    return arms


def write_json(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, allow_nan=False, indent=2 if 'scores' in path.name else None),
                    encoding='utf8')
    temp.replace(path)


def summarize(rows):
    totals = benchmark.report(rows)
    feasible = [r for r in rows if r['case'] != 'edge']
    for name, result in totals['overall'].items():
        result['feasible_stalled'] = sum(row['arms'][name]['stalled'] for row in feasible)
        if name in ('P_B', 'P_B_guard', 'blind', 'blind_guard'):
            continue
        suffix = '_guard' if name.endswith('_guard') else ''
        comparisons = ['blind', 'P_B']
        if name.startswith('C') and 'E' in totals['overall']:
            comparisons.append('E')
        pairs = {}
        for other in comparisons:
            ref = other + suffix
            diff = {}
            for metric, samples in [('success', feasible), ('hit', rows), ('stalled', feasible)]:
                a = [r['arms'][name][metric] for r in samples]
                b = [r['arms'][ref][metric] for r in samples]
                diff[metric] = dict(both=sum(x and y for x, y in zip(a, b)),
                                    only_model=sum(x and not y for x, y in zip(a, b)),
                                    only_control=sum(y and not x for x, y in zip(a, b)))
            pairs[ref] = diff
        result['paired'] = pairs
    return totals


def versions_for(arms):
    from runtime import fusion_q, world_q
    paths = dict(fusion=fusion_q.__file__, policy=benchmark.__file__, predictor=world_q.__file__,
                 runner=__file__, P_B=benchmark.ROOT / 'world_p/models/B_E_71001.pt')
    paths.update({name: ROOT / 'models' / f'{name}_72001.pt' for name in arms})
    return {k: digest(p) for k, p in paths.items()}


def evaluate(indices, arms=('C', 'E'), resume=False, batch=16):
    import torch
    from runtime.world_q import Player
    torch.set_num_threads(1)
    stamps = versions_for(arms)
    models = {a: Player(ROOT / 'models' / f'{a}_72001.pt') for a in arms}
    folder = OUT / 'episodes'
    folder.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    rows = []
    with torch.inference_mode():
        for offset in range(0, len(indices), batch):
            scenes = [Scene(i) for i in indices[offset:offset+batch]]
            frames = [replay(s, stamps['fusion']) for s in scenes]
            group = []
            for scene, obs in zip(scenes, frames, strict=True):
                i = scene.index
                cached = OUT / 'features' / f'{i:03d}.npz'
                group.append(dict(index=i, seed=scene.seed, case=scene.case,
                                  feature_hash=digest(cached), arms=controls(scene, obs, stamps),
                                  stamps=stamps, probes={}))
            for arm, player in models.items():
                key = [k for k in stamps if k not in arms or k == arm]
                pending = []
                for j, row in enumerate(group):
                    file = folder / f"{row['index']:03d}.json"
                    if resume and file.exists():
                        old = json.loads(file.read_text())
                        if (arm in old['arms'] and old['seed'] == row['seed']
                                and old['feature_hash'] == row['feature_hash']
                                and all(old['stamps'].get(k) == stamps[k] for k in key)):
                            for suffix in ('', '_guard'):
                                row['arms'][arm+suffix] = old['arms'][arm+suffix]
                            if arm in old['probes']:
                                row['probes'][arm] = old['probes'][arm]
                            continue
                    pending.append(j)
                if not pending:
                    continue
                results = paired_runs(player, [scenes[j] for j in pending], [frames[j] for j in pending])
                for k, j in enumerate(pending):
                    for flag, suffix in enumerate(('', '_guard')):
                        group[j]['arms'][arm+suffix] = annotate(scenes[j], results[2*k+flag])
                    if scenes[j].case == 'plane':
                        group[j]['probes'][arm] = benchmark.maneuvers(frames[j][5], player)
            for row in group:
                write_json(folder / f"{row['index']:03d}.json", row)
            rows.extend(group)
            print(len(rows), '/', len(indices), 'elapsed', round(perf_counter()-start, 1),
                  'GPU MiB', round(torch.cuda.max_memory_allocated()/2**20, 1), flush=True)
    if stamps != versions_for(arms):
        raise ValueError('Evaluation inputs changed')
    totals = summarize(rows)
    totals['stamps'] = stamps
    filename = 'partial.json'
    if sorted(indices) == list(range(COUNT)):
        filename = 'scores.json' if set(arms) == {'C', 'E'} else 'scores_' + ''.join(arms) + '.json'
    write_json(OUT / filename, totals)
    for name, data in totals['overall'].items():
        print(name, {k: data[k] for k in ('hit', 'edge_case_breaches', 'safe_arrivals', 'feasible_stalled')})


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--indices', nargs='+', type=int)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=('C', 'E'), default=('C', 'E'))
    parser.add_argument('--resume', action='store_true', help='Reuse prior arms with matching observations and provenance')
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    indices = args.indices or [j + 32*k for j in range(32) for k in range(COUNT//32)]
    if args.prepare:
        prepare(indices)
    else:
        evaluate(indices, args.arms, args.resume, args.batch)


if __name__ == '__main__':
    run()
