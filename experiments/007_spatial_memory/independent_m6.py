"""Six independent M6 cameras. Stream clean MuJoCo RGB, retain numerical estimates only."""
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
import traceback

import cv2
import numpy as np

if __package__:
    from . import routes_m6 as routes
else:
    import routes_m6 as routes


OUT = routes.OUT/'independent'
GROUPS = ('r6', 'r8', 'free_visible', 'free')
SECONDS = (30, 30, 60, 60, 120, 120)
SEED = 965000
FPS = routes.FPS


def simulator():
    """Use a private schedule for the original H layout and sensor functions."""
    spec = importlib.util.spec_from_file_location((__package__ or '')+'._independent_scene',
                                                  Path(routes.SIM.__file__))
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    sim.SEEDS['long'] = SEED
    return sim


def camera(sim, rng, n):
    """Combine two non-synchronized translations and rotations without an endpoint reset."""
    t = np.arange(n+1)/FPS
    phases = rng.uniform(-np.pi, np.pi, 8)
    period = np.array([8.7, 12.3, 14.9, 6.9, 9.4, 5.8, 19.2, 24.7])*rng.uniform(.87, 1.15, 8)
    a, b, c, d, e, f, g, h = np.sin(2*np.pi/period[:, None]*t+phases[:, None])
    start = rng.uniform([-.125, -.29], [.125, -.14])
    height, reach = rng.uniform([.54, .31], [.77, .51])
    yaw = rng.uniform(-.12, .12)
    eye = np.column_stack([start[0]-reach*np.sin(yaw)+.07*a+.04*g,
                           start[1]-reach*np.cos(yaw)+.05*b+.022*h,
                           height+.034*c+.014*d])
    axes = sim.g.camera_axes(yaw+.14*d+.056*g, np.arctan2(reach, height)+.067*e+.022*a,
                             .063*f+.027*h)
    return start, eye, axes


def geometry(sim, m, data, template, i):
    seed = SEED+i
    surface, obstacle = sim.layout(m, data, template, seed)
    n = SECONDS[i]*FPS
    rng = np.random.default_rng([seed, 760])
    focal = 180./np.tan(np.deg2rad(m.cam_fovy[0])/2)
    mocap = np.tile(data.mocap_pos[0], (n+1, 1))
    for attempt in range(1, 101):
        start, eye, axes = camera(sim, rng, n)
        H = sim.g.matrices(eye, axes, focal)
        origin = routes.geo.project(H, start)
        gap = float(routes.geo.norm(origin[-1]-origin[0]))
        if gap < 18. or not routes.visible(origin).all():
            continue
        unit = routes.audit.body_length(eye[0], axes[0], focal)
        pose = (eye, axes, focal)
        _, masks = routes.audit.check(m, data, np.tile(start, (n+1, 1)), unit, pose, mocap)
        if not all(a.all() for a in masks.values()):
            continue
        scene = dict(seed=seed, H=H, camera=pose, mocap=mocap, start=start, click=origin[0].astype('f'))
        plans = routes.plan(m, data, scene)
        if not all(key in plans for key in GROUPS):
            continue
        info = dict(seed=seed, group=i, seconds=SECONDS[i], frames=n+1, steps=n, attempt=attempt,
                    surface=surface, obstacle=obstacle, focal_px=focal, origin_gap_px=gap,
                    length_m=unit, routes={k:routes.record(plans[k]) for k in GROUPS})
        return scene, {k:plans[k] for k in GROUPS}, info
    raise ValueError(f'No feasible paired geometry for seed {seed}')


def render(channel):
    """Keep OpenGL separate from CUDA. The pipe applies backpressure to the renderer."""
    try:
        cv2.setNumThreads(1)
        sim = simulator()
        m, data, template = sim.g.sim.renderer()
        with sim.mj.Renderer(m, 360, 640) as renderer:
            for i in range(len(SECONDS)):
                scene, plans, info = geometry(sim, m, data, template, i)
                channel.send((scene, plans, info))
                sim.mj.mjr_uploadTexture(m, renderer._mjr_context, 0)
                sensor = sim.g.sensor_effects(info['seed'])
                eye, axes, _ = scene['camera']
                for t, (position, orientation) in enumerate(zip(eye, axes, strict=True)):
                    sim.g.pose_camera(m, data, position, orientation)
                    renderer.update_scene(data, camera='eye')
                    rgb = renderer.render()
                    sim.g.apply_sensor(rgb, sensor, t, info['steps'])
                    channel.send_bytes(rgb.reshape(-1))
    except BrokenPipeError:
        pass
    except Exception:
        channel.send_bytes(traceback.format_exc().encode())
        raise
    finally:
        channel.close()


def observe(player, frames, click, commands):
    """Use the live M6 camera pipeline and check D online on the 6 L route."""
    digest = hashlib.sha256()
    first = next(frames)
    digest.update(first)
    player.reset(first, click)
    native = player.initialize.output[0].cpu().numpy()
    scale = routes.geo.DISPLAY/routes.geo.center_scale(native)
    m = native.astype(float)*scale
    np.testing.assert_allclose(m, player.desk.m.ravel(), atol=1.e-8, rtol=0.)
    chart = np.empty((len(commands), 3, 3))
    wide, ok = np.empty_like(chart), np.zeros(len(commands), bool)
    online = np.empty_like(commands)
    for t, (rgb, command) in enumerate(zip(frames, commands, strict=True)):
        digest.update(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        p, raw, h, _ = player.desk.step(gray, command)
        chart[t] = h.astype('f')
        wide[t], ok[t] = player.bank.step(gray, chart[t])
        online[t] = player.filter.step(p, raw, chart[t], wide[t], ok[t])
    return (m, scale, chart, wide, ok), online, digest.hexdigest()


def estimate(replay, inputs, click, commands):
    """The same camera estimates serve every action stream. Labels are unavailable here."""
    m, scale, chart, wide, ok = inputs
    first, raw, size = replay.project_route(m, scale, click, commands, chart)
    out = replay.smooth_m6.compare(first, raw, chart, wide, ok)
    w = raw.copy()
    w[ok] = replay.view_m5.transform(wide[ok], first[ok])
    out.update(A=raw, W=w, accept=ok, size=size)
    for key in 'AWBCD':
        out[key] = np.vstack([click, out[key]])
    return out


def export(replay, i, scene, plans, info, inputs, online):
    birth = routes.visible(routes.geo.project(scene['H'], scene['start']))[1:]
    if not birth.all():
        raise ValueError('Origin outside frame')
    for key in GROUPS:
        plan = plans[key]
        out = estimate(replay, inputs, scene['click'], plan['commands'])
        if key == 'r6':
            delta = routes.geo.norm(out['D'][1:]-online)
            info['max_online_delta_px'] = float(delta.max())
            if delta.max() > .005:
                raise ValueError('Streaming and replay disagree')
        out.update(seed=scene['seed'], kind=key, cluster=i, birth_inside=birth,
                   inv=np.linalg.inv(scene['H']), length_m=plan['length_m'])
        out.update({k:plan[k] for k in ('target','distance','physical','framed','inside','safe')})
        routes.paths.save(routes.paths.path(OUT/key, i), **out)


def main():
    if __package__:
        from . import benchmark_m6 as benchmark
    else:
        import benchmark_m6 as benchmark
    benchmark.vision_g.prepare()
    start = perf_counter()
    player = benchmark.Stream()
    context = mp.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(target=render, args=(sender,), daemon=True)
    worker.start()
    sender.close()
    report = dict(fps=FPS, splits=GROUPS, source=benchmark.replay.fingerprint(), scenes=[])
    try:
        with benchmark.torch.inference_mode():
            for i in range(len(SECONDS)):
                scene, plans, info = receiver.recv()
                print('Geometry', info['seed'], info['surface'], info['steps'], flush=True)

                def frames():
                    for t in range(info['frames']):
                        buffer = receiver.recv_bytes()
                        if len(buffer) != 360*640*3:
                            raise RuntimeError(buffer.decode(errors='replace'))
                        if t == 150 or (t and t%600 == 0):
                            print(i, t, round(perf_counter()-start, 1), 's', flush=True)
                        yield np.frombuffer(buffer, np.uint8).reshape(360, 640, 3)

                inputs, online, sha = observe(player, frames(), scene['click'], plans['r6']['commands'])
                export(benchmark.replay, i, scene, plans, info, inputs, online)
                info['rgb_sha256'] = sha
                report['scenes'].append(info)
                print('Saved', i, round(perf_counter()-start, 1), 's', flush=True)
    finally:
        receiver.close()
        worker.join(5.)
        if worker.is_alive():
            worker.terminate()
            worker.join()
    if worker.exitcode != 0:
        raise RuntimeError(f'Renderer exited with {worker.exitcode}')
    report.update(seconds=perf_counter()-start, total_steps=sum(SECONDS)*FPS)
    (routes.OUT/'independent.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
