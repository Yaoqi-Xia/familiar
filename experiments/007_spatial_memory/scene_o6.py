"""Controlled 007-O6 camera passes over a fixed MuJoCo desk.

Only RGB and the initial click go to the tracker. The other fields in frame()
are independent scoring labels. World axes follow 007-O, with +Z up.
"""
import cv2
import mujoco as mj
import numpy as np

from .scene_o import FPS, H, W, Prop, Scene, Studio


COUNT, STEPS = 8, 180
PHASES = ((8, 'still'), (33, 'approach'), (44, 'near'), (66, 'retreat'),
          (91, 'high'), (120, 'low'), (153, 'side'), (180, 'return'))


class Scene6(Scene):
    """A repeatable 12 s move, including a final return to the original pose."""

    def __init__(self, index, studio=None):
        if not 0 <= index < COUNT:
            raise ValueError('Expected scene index in [0,7]')
        self.index = int(index)
        self.case = 'camera'
        self.seed = 907600 + self.index
        rng = np.random.default_rng(self.seed)
        self.fovy = (48., 53., 43., 51., 55., 46., 49., 45.)[index]
        self.elevation = (47., 58., 39., 43., 53., 50., 56., 41.)[index]
        self.distance = rng.uniform(.67, .91)
        self.target = np.array([0., .45, 0.]) if index == 0 else rng.uniform(
            [-1.1, -.4, 0.], [1.1, 1.2, 0.])
        f = .5 * H / np.tan(np.deg2rad(self.fovy)*.5)
        self.K = np.array([[f, 0., (W-1)/2], [0., f, (H-1)/2], [0., 0., 1.]])
        # Reuse the 24 px/L area scale at the initial principal point.
        self.length_m = 24.*self.distance/(f*np.sqrt(np.sin(np.deg2rad(self.elevation))))
        self.bounds = np.array([-13., 13., -6.7, 7.5])
        self.surface = 'wood' if index % 2 == 0 else 'stone'
        flip = 1. if index % 4 < 2 else -1.
        self.props = [Prop(-5.3*flip, 1.7, .95, .95, 1.84, True),
                      Prop(-5.3*flip, 1.7, .81, .81, 1.85, True, 1.84),
                      Prop(5.9*flip, .1, 1.5, 1.9, .35),
                      Prop(5.9*flip, .1, 1.55, 1.95, .42, base=.35)]
        self._shared = studio is not None
        self.studio = studio
        self._cache = {}
        # Each key specifies distance ratio, elevation, yaw and desk target shift.
        home = (1., self.elevation, 0., 0., 0.)
        near = (.59, self.elevation, 0., 0., 0.)
        high = (.86, 75., 0., .5, -.35)
        low = (.89, 27., 0., -.45, .3)
        side = (.80, 42., 35.*(-1)**index, .45, .2)
        self._keys = ((0, home), (7, home), (33, near), (43, near), (65, home),
                      (86, high), (90, high), (116, low), (119, low),
                      (150, side), (152, side), (176, home), (179, home))
        self.click = self._view(0)[2][:2, 2].copy()

    def _setup(self):
        super()._setup()
        model = self.studio.model
        if self.surface == 'wood':
            # Break up the nearly parallel grain with small pores and knots.
            rng = np.random.default_rng([self.seed, 6])
            rgb = model.tex_data.reshape(384, 768, 3)
            shade = cv2.resize(rng.normal(1., .09, (120, 210)), (768, 384),
                               interpolation=cv2.INTER_CUBIC)
            for x, y in rng.integers([30, 10], [738, 374], size=(40, 2)):
                dy, dx = np.ogrid[-10:10, -30:30]
                r = np.hypot(dx/11., dy/3.)
                shade[y-10:y+10, x-30:x+30] -= (.15 + .12*np.cos(12*r))*np.exp(-r*r*.73)
            rgb[:] = np.clip(rgb*shade[..., None], 0, 255)
            mj.mjr_uploadTexture(model, self.studio.renderer._mjr_context, 0)
        if self.index == 0:
            for j, rgb in enumerate(((.30, .60, .58), (.20, .095, .055),
                                     (.97, .90, .77), (.13, .30, .38))):
                model.geom(f'p{j}').rgba[:3] = rgb

    def key(self, step):
        return step % STEPS

    def _view(self, step):
        step = self.key(step)
        for (a, start), (b, end) in zip(self._keys, self._keys[1:]):
            if step <= b:
                t = .5 - .5*np.cos(np.pi*(step-a)/(b-a))
                ratio, elevation, yaw, dx, dy = np.add(start, t*np.subtract(end, start))
                break
        elevation, yaw = np.deg2rad([elevation, yaw])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.])
        back = np.array([np.cos(elevation)*np.sin(yaw), -np.cos(elevation)*np.cos(yaw),
                         np.sin(elevation)])
        eye = (self.target+[dx, dy, 0.])*self.length_m + self.distance*ratio*back
        cv = np.stack((right, np.cross(right, back), -back))
        h = self.K @ np.column_stack((cv[:, :2]*self.length_m, -cv@eye))
        return eye, cv, h/h[2, 2]

    def frame(self, step):
        """Render RGB and metric depth. eye_l is in lengths, cv rows are right/down/forward."""
        result = super().frame(step)
        eye, cv, _ = self._view(step)
        phase = next(name for end, name in PHASES if self.key(step) < end)
        result.update(cv=cv, eye_l=eye/self.length_m, phase=phase)
        return result
