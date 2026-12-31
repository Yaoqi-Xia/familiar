"""007-M6. Generate and audit new radial actions on archived H long cameras.

Only scene generation and auditing use simulator data. The background RGB,
camera sequence, first contact, and shared first-view length are unchanged.
"""
import json
from time import perf_counter

import numpy as np

if __package__:
    from . import clearance_i as audit, scale_i as geo, tracks_h as paths
else:
    import clearance_i as audit, scale_i as geo, tracks_h as paths


OUT = paths.ROOT / 'smooth_m6'
GROUPS = ('r4', 'r6', 'r8', 'free', 'free_visible')
FPS = 15
PERIOD = 225
SIM = audit.sim


def progress(steps):
    """Six seconds out, 35 frames at radius, six seconds back, ten frames home."""
    if steps % PERIOD:
        raise ValueError('Require complete 15 s cycles')
    t = np.arange(steps+1) % PERIOD
    # Nine-step linear speed ramps on each side of the constant-speed segment.
    speed = np.minimum(1., np.minimum(np.arange(1, 91), np.arange(90, 0, -1))/10.)
    ramp = np.r_[0., speed.cumsum()/speed.sum()]
    ramp[-1] = 1.
    return ramp[np.minimum(np.clip(t, 0, 90), np.clip(215-t, 0, 90))]


def visible(xy):
    return ((xy >= 0.) & (xy <= [639., 359.])).all(-1)


def bounds(m, d, start, radius):
    """Intersect radial segments with the real desk edge and expanded prop envelopes."""
    g = m.geom('desk').id
    center = d.geom_xpos[g, :2]-start
    half = m.geom_size[g, :2]-radius
    corners = center + half*np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    angles = np.r_[np.deg2rad(np.arange(0., 360., .5)), np.arctan2(corners[:, 1], corners[:, 0])]
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    inv = 1./np.where(abs(directions)<1.e-12, 1.e-12, directions)
    length = ((center + np.sign(inv)*half)*inv).min(1)
    # Scene G merges the keyboard into a single envelope. Replace its old 31 mm
    # clearance by the per-camera virtual radius. I's independent solid and ray
    # checks below remain mandatory on every sample of every accepted route.
    lo, hi = SIM.g._occupied(m, d)
    lo, hi = lo+.031-radius-start, hi-.031+radius-start
    a, b = inv[:, None]*lo, inv[:, None]*hi
    enter = np.minimum(a, b).max(-1)
    leave = np.maximum(a, b).min(-1)
    blocked = np.where(leave >= np.maximum(0., enter), enter, np.inf)
    return directions, np.maximum(0., np.minimum(length, blocked.min(1))-1.e-6)


def view_limits(camera, start, radius, phase, directions):
    """Largest travel satisfying all four frustum planes at every sampled pose."""
    eye, axes, f = camera
    local = np.einsum('ti,tij->tj', np.r_[start, radius]-eye, axes)
    limit = np.full(len(directions), np.inf)
    for j in (0, 1):
        c = geo.CENTER[j]
        for sign in (-1., 1.):
            slack = -c*local[:, 2]+sign*f*local[:, j]-radius*np.hypot(c, f)
            if slack.min() < -1.e-8:
                raise ValueError('Stationary body crosses a frustum plane')
            slope = (c*axes[:, :2, 2]-sign*f*axes[:, :2, j])*phase[:, None]
            maximum = (slope/np.maximum(slack[:, None], 1.e-10)) @ directions.T
            limit = np.minimum(limit, 1./np.maximum(1.e-12, maximum.max(0)))
    return np.maximum(0., limit-1.e-6)


def route(m, d, data, phase, unit, direction, reach):
    """Return independently checked coordinates, never a model input other than commands."""
    displacement = (phase*reach)[:, None]*direction
    world = data['start']+displacement*unit
    camera = data['camera']
    try:
        xy, masks = audit.check(m, d, world, unit, camera, data['mocap'])
    except ValueError as exc:
        if 'behind the camera' in str(exc):
            return None
        raise
    physical = masks['desk'] & masks['props'] & masks['ray']
    if not physical.all():
        return None
    np.testing.assert_allclose(xy, geo.project(data['H'], world), atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(xy[0], data['click'], atol=.0001, rtol=0.)
    framed = masks['frame'][1:]
    return dict(seed=data['seed'], commands=np.diff(displacement, axis=0), target=xy,
                distance=phase[1:]*reach, physical=physical[1:], framed=framed,
                inside=visible(xy[1:]), safe=physical[1:] & framed,
                direction=direction, length_m=unit, peak_l=reach)


def plan(m, d, data):
    camera = data['camera']
    unit = audit.body_length(camera[0][0], camera[1][0], camera[2])
    np.testing.assert_allclose(unit, .01*geo.DISPLAY/geo.center_scale(geo.coefficients(data['H'][0])))
    phase = progress(len(data['H'])-1)
    directions, maximum = bounds(m, d, data['start'], unit/2)
    in_view = np.minimum(maximum, view_limits(camera, data['start'], unit/2, phase, directions))
    result = {}

    def evaluate(j, reach):
        return route(m, d, data, phase, unit, directions[j], reach)

    # Search each heading at its geometric limit. Retain the longest candidate
    # that passes ray, desk and prop checks, without a body-length cutoff.
    picked = {}
    for key, extent in (('free', maximum), ('free_visible', in_view)):
        for j in np.argsort(-extent, kind='stable'):
            if extent[j] <= 0.:
                break
            row = evaluate(j, extent[j]/unit)
            if row is not None and (key=='free' or row['safe'].all()):
                result[key] = row
                picked[key] = j
                break
    # Use a common heading for every reachable fixed radius. Prefer the
    # longest all-visible route. If necessary, search other directions.
    for radius in (8, 6, 4):
        key = 'r'+str(radius)
        order = list(picked.values())[::-1]+np.argsort(-in_view, kind='stable').tolist()
        for j in dict.fromkeys(order):
            if in_view[j] < radius*unit:
                continue
            row = evaluate(j, radius)
            if row is not None and row['safe'].all():
                result[key] = row
                picked[key] = j
                break
    return result


def load(m, d, template, i):
    with np.load(paths.source('long', i)) as z:
        h, start = z['H'], z['world'][0]
        anchor = geo.project(h, start)
        np.testing.assert_allclose(anchor, z['anchor'], atol=.0001, rtol=0.)
        if not visible(anchor).all():
            return None
        seed = int(z['seed'])
        if seed != SIM.SEEDS['long']+i or int(z['fps']) != FPS:
            raise ValueError('Camera schedule mismatch')
        if SIM.layout(m, d, template, seed) != (str(z['surface']), str(z['obstacle'])):
            raise ValueError('Desk layout mismatch')
        camera = (z['eye'], z['axes'], float(z['focal']))
        mocap = z['mocap']
        if (mocap != mocap[0]).any():
            raise ValueError('Expected static props')
        return dict(seed=seed, H=h, start=start, click=z['xy'][0], camera=camera, mocap=mocap)


def record(row):
    v = geo.norm(row['commands'])*FPS
    r = row['distance']
    return dict(steps=len(v), direction=row['direction'].tolist(),
                heading_deg=float(np.degrees(np.arctan2(*row['direction'][::-1]))),
                max_l=float(r.max()), peak_l_s=float(v.max()), peak_m_s=float(v.max()*row['length_m']),
                safe=int(row['safe'].sum()), inside=int(row['inside'].sum()),
                at_peak=int((r==r.max()).sum()), from_6_through_8=int(((r>=6.) & (r<=8.)).sum()),
                above_8=int((r>8.).sum()))


def main():
    m, d, template = SIM.g.sim.renderer()
    start = perf_counter()
    groups = {k:{} for k in GROUPS}
    ids = []
    for i in range(SIM.COUNTS['long']):
        data = load(m, d, template, i)
        if data is None:
            continue
        ids.append(i)
        routes = plan(m, d, data)
        for k, row in routes.items():
            paths.save(paths.path(OUT/'routes'/k, i), **row)
            groups[k][i] = record(row)
        print(i, {k:round(float(row['peak_l']), 3) for k,row in routes.items()},
              round(perf_counter()-start, 1), 's', flush=True)
    if len(ids) != 33:
        raise ValueError('Unexpected always-visible cohort')
    summary = {}
    for k, rows in groups.items():
        missing = sorted(set(ids)-rows.keys())
        summary[k] = dict(ids=list(rows), clips=len(rows), missing=missing,
                          reason='No audited heading at the required radius and full framing' if missing else None,
                          **{a:sum(row[a] for row in rows.values()) for a in
                             ('steps','safe','inside','at_peak','from_6_through_8','above_8')})
    report = dict(ids=ids, fps=FPS, cycle_steps=PERIOD, phases=[90,35,90,10],
                  angle_step_deg=.5, bounds='Desk, expanded prop envelopes, independent sampled rays and solid checks',
                  summary=summary, groups=groups)
    (OUT/'routes.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(summary)


if __name__ == '__main__':
    main()
