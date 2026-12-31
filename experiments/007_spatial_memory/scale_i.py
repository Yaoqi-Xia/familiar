"""Planar changes of units, projected footprints and independent 007-I scoring labels."""
import numpy as np

CENTER = np.array([319.5, 179.5])
NOMINAL = 5.0  # cm per original body diameter
DISPLAY = 24.0  # area-equivalent px per virtual length at the first view center


def norm(x):
    return np.linalg.norm(x, axis=-1)


def project(h, p):
    """Transform one or more 2D points without hiding a projective singularity."""
    q = (h[..., :2] @ p[..., None])[..., 0] + h[..., 2]
    if np.any(np.abs(q[..., 2]) < 1e-9) or not np.isfinite(q).all():
        raise ValueError("Undefined planar projection")
    return q[..., :2] / q[..., 2:]


def local_scale(h, p):
    """Geometric mean of the two singular values of the projective Jacobian."""
    depth = (h[..., 2, :2] * p).sum(-1) + h[..., 2, 2]
    if np.any(depth <= 1e-8):
        raise ValueError("Point behind projected desk")
    return np.sqrt(np.abs(np.linalg.det(h)) / depth**3)


def center_scale(m):
    a, b, _, d, e, _ = np.asarray(m, float)
    det = a * e - b * d
    if not np.isfinite(det) or det >= 0:
        raise ValueError("Incorrect desk orientation")
    return float(np.sqrt(-det))


def projection(m):
    """Return a map from image-centered desk coordinates to the first RGB frame."""
    h = np.column_stack((np.asarray(m, float).reshape(2, 3).T, [0., 0., 1.]))
    h[:2] += CENTER[:, None] * h[2]
    return h


def coefficients(h):
    """Simulator-only centered mapping for an input in cm and an original H in m."""
    z = np.linalg.solve(h, np.r_[CENTER, 1.])[2]
    rel = h.copy()
    rel[:2] -= CENTER[:, None] * h[2]
    return (rel[:, :2].T * (0.01 * z)).reshape(6)


def convert(commands_l, m):
    """No simulator labels. A single conversion applies to every click in the session."""
    cm_per_length = DISPLAY / center_scale(m)
    return (commands_l * cm_per_length).astype('f'), cm_per_length


def at_click(commands_l, m, click):
    """Control that resets apparent size at each spawn on the same desk."""
    h = projection(m)
    position = project(np.linalg.inv(h), click)
    return (commands_l * (DISPLAY / local_scale(h, position))).astype('f')


def footprint(m, chart, points_cm, length_cm):
    """The additive contact correction translates the marker without resizing it."""
    first = projection(m)
    maps = np.concatenate([first[None], chart @ first])
    return local_scale(maps, points_cm) * length_cm


def labels(h, world, paired):
    """Construct targets from the simulator, independently of learned geometry."""
    model = coefficients(h[0])
    length_m = 0.01 * DISPLAY / center_scale(model)
    ratio = length_m / (NOMINAL * .01)
    virtual_world = world[0] + (world - world[0]) * ratio
    result = dict(truth=project(h, world), virtual=project(h, virtual_world),
                  virtual_size=local_scale(h, virtual_world) * length_m,
                  length_m=length_m, oracle=model)
    if paired:
        result['paired'] = project(h, world[-1] + (world - world[-1]) * ratio)
    return result
