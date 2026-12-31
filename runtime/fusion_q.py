"""007-Q. First-person RGB with same-frame desk-referenced MoGe observations."""
import cv2
import numpy as np

from .spatial_map import _plane


ACTIVE = slice(28, 100)
SHAPE = (128, 128, 10)
_V, _U = np.mgrid[2:360:5, 2:640:5].astype('f')


def _basis(depth, K, H):
    """Fit a support frame from the estimated chart and a single depth map."""
    if not (np.isfinite(H).all() and np.isfinite(K).all() and abs(H[2, 2]) > 1.e-9):
        raise ValueError('Invalid chart')
    H = H / H[2, 2]
    plane, unit = _plane(depth, K, H, False)
    n = plane[:3]
    rays = np.linalg.solve(K, H)
    ref = rays[:, 2]
    intersection = -plane[3] / (n @ ref)
    if not (np.isfinite(unit) and unit > 0 and intersection > 0):
        raise ValueError('Invalid support scale')
    # Differentiate ray-plane intersection along chart +X and +Y at origin.
    tangent = rays[:, :2] - np.outer(ref, (n @ rays[:, :2]) / (n @ ref))
    u, s, vt = np.linalg.svd(tangent, full_matrices=False)
    if s[1] <= 1.e-6 * s[0]:
        raise ValueError('Degenerate support frame')
    # Keep both chart axes close to their projected directions. +Z points up.
    axes = np.column_stack((u @ vt, n))
    return (intersection * ref).astype('f'), axes.astype('f'), unit


def pack(rgb, obs, H):
    """Return [128,128,10] float16 without rotating or cropping the RGB image.

    RGB in [-1,1], desk XYZ in L before pet translation, unit normals, valid bit.
    Invalid geometry is zero. Padding has no RGB or geometry. Camera and chart
    must come from the same source frame. No pet yaw or future pose enters here.
    """
    if rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected clean 640 x 360 RGB8')
    out = np.zeros(SHAPE, dtype=np.float16)
    area = out[ACTIVE]
    area[..., :3] = cv2.resize(rgb, (128, 72), interpolation=cv2.INTER_AREA) / np.float32(127.5) - 1.
    if obs is None:
        return out
    if obs.depth.shape != rgb.shape[:2] or obs.normal.shape != rgb.shape:
        raise ValueError('Mismatched RGB and geometry dimensions')
    K = np.asarray(obs.K, float)
    try:
        with np.errstate(divide='raise', invalid='raise'):
            origin, axes, unit = _basis(obs.depth, K, np.asarray(H, float))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return out
    # Geometry uses the exact center of each 5x5 RGB cell. Do not blend depths
    # across discontinuities. Normals are oriented towards visible surfaces.
    z = obs.depth[2::5, 2::5]
    normals = np.asarray(obs.normal[2::5, 2::5], dtype='f')
    valid = np.isfinite(z) & (z > 0) & np.isfinite(normals).all(-1)
    normals = np.where(valid[..., None], normals, 0.)
    length = np.linalg.norm(normals, axis=-1)
    valid &= length > 1.e-6
    rays = np.stack(((_U-K[0, 2])/K[0, 0], (_V-K[1, 2])/K[1, 1], np.ones_like(z)), -1).astype('f')
    xyz = (rays * np.where(valid, z, 0.)[..., None] - origin) @ axes / unit
    normals = normals @ axes / np.maximum(1.e-6, length[..., None])
    valid &= np.isfinite(xyz).all(-1) & (np.abs(xyz).max(-1) < 256)
    area[..., 3:6] = np.where(valid[..., None], xyz, 0.)
    area[..., 6:9] = np.where(valid[..., None], normals, 0.)
    area[..., 9] = valid
    return out
