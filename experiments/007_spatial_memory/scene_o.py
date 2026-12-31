"""007-O held-out procedural desktops. RGB is the only sensor observation.

The desk frame is in body lengths, with the click at (0,0), +x right, +y
away and +z up. K and H use pixel centers. Depth is camera z in meters.
Labels are 0 off desk, 1 desk, 2 high, 3 low and 4 smaller protrusions.
Repeated images share buffers. Treat each returned dictionary as read-only.
"""
from dataclasses import dataclass
import cv2
import mujoco as mj
import numpy as np


W, H, FPS, STEPS = 640, 360, 15, 150
CASES = ('plane', 'single', 'gap', 'levels', 'edge', 'dynamic', 'camera', 'hard')
COUNT = 32 * len(CASES)
APPEAR, REMOVE = 30, 90
_XML = """
<mujoco>
  <statistic extent="4"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <quality shadowsize="1024" offsamples="0"/>
    <map znear=".005" zfar="4"/>
    <headlight ambient=".40 .40 .40" diffuse=".24 .24 .24" specular=".10 .10 .10"/>
  </visual>
  <asset>
    <texture name="grain" type="2d" builtin="flat" width="768" height="384" rgb1=".7 .6 .4"/>
    <material name="top" texture="grain" specular=".09"/>
  </asset>
  <worldbody>
    <camera name="eye" pos="0 0 1" fovy="50"/>
    <light type="spot" pos="-.25 -.25 1.65" dir="0 0 -1" cutoff="65"
           diffuse=".62 .60 .58" specular=".48 .48 .48" castshadow="true"/>
    <geom type="box" size="4 4 .02" pos="0 0 -.75" rgba=".27 .29 .32 1"/>
    <geom type="box" size="3 .02 2" pos="0 1.4 .4" rgba=".74 .72 .69 1"/>
    <geom name="desk" type="box" size="1 .6 .017" pos="0 0 -.017" material="top"/>
    <!-- A nonzero template offset prevents compiler aliasing to the world frame. -->
    <geom name="p0" type="box" pos="0 0 .2" size=".2 .2 .2"/>
    <geom name="p1" type="box" pos="0 0 .2" size=".2 .2 .2"/>
    <geom name="p2" type="box" pos="0 0 .2" size=".2 .2 .2"/>
    <geom name="p3" type="box" pos="0 0 .2" size=".2 .2 .2"/>
  </worldbody>
</mujoco>
"""


class Studio:
    """Single-threaded rendering resource shared explicitly across serial scenes."""
    def __init__(self):
        self.model = mj.MjModel.from_xml_string(_XML)
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, H, W)
        self.active = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()


@dataclass(frozen=True)
class Prop:
    x: float
    y: float
    rx: float
    ry: float
    height: float
    round: bool = False
    base: float = 0.

    @property
    def label(self):
        return 2 if self.height >= .5 else 3 if self.height >= .25 else 4

    def contains(self, x, y):
        if self.round:
            return (x-self.x)**2 + (y-self.y)**2 <= self.rx**2
        return (np.abs(x-self.x) <= self.rx) & (np.abs(y-self.y) <= self.ry)


def _props(case, i, rng):
    u = rng.uniform
    x, y = u(2.65, 3.35), u(-.29, .29)
    radius = u(.62, .97)
    mug = Prop(x, y, radius, radius, u(1.25, 2.25), True)
    book = Prop(x, y, u(.85, 1.35), u(.95, 1.70), u(.28, .47))
    if case == 'gap':
        gap = u(.55, 1.15) if i % 2 else u(1.55, 2.25)
        return [Prop(x, (radius + gap/2)*d, radius, radius, u(1.2, 2.1), True)
                for d in (-1, 1)]
    if case == 'levels':
        return [book, Prop(x+.2, y+.3, book.rx*.63, book.ry*.57,
                          book.height+u(.30, .48), base=book.height),
                Prop(x-.7, -3.3, 1., .72, .19)]
    if case == 'camera':
        return [mug, Prop(4.5, 3.0, 1.2, .8, .36)]
    if case in ('single', 'hard'):
        return [book if i % 3 == 0 else mug]
    return [mug] if case == 'dynamic' else []


def _texture(rng, kind):
    """Opaque surfaces include wood, speckled, low-texture and glossy variants."""
    h, w = 384, 768
    def field(rows, cols):
        return cv2.resize(rng.standard_normal((rows, cols), dtype=np.float32),
                          (w, h), interpolation=cv2.INTER_CUBIC)
    base = rng.uniform(110., 219., 3)
    if kind == 'wood':
        base = np.array([1., .75, .54])*rng.uniform(145., 224.)
        shade = (1 + .08*field(124, 14) + .035*field(h, w)
                 + .072*np.sin(np.arange(h)[:, None]*.98+field(5, 7)*4))
    elif kind == 'stone':
        base = rng.uniform(130., 211.) * rng.uniform(.88, 1.1, 3)
        shade = 1 + .15*field(30, 64) + .07*field(150, 300) + .09*field(h, w)
    elif kind == 'stripes':
        shade = 1 + .16*np.sin(np.arange(w)/3.) + .01*field(h, w)
    else:
        shade = 1 + (.009 if kind == 'glossy' else .004)*field(7, 13)
    return np.clip(shade[..., None]*base, 0, 255).astype(np.uint8)


class Scene:
    """Use with Scene(index) as s, or pass studio= for a serial batch."""
    def __init__(self, index, studio=None):
        if not 0 <= index < COUNT:
            raise ValueError('Expected scene index in [0,255]')
        self.index = int(index)
        self.case = CASES[self.index//32]
        self.seed = 907000 + self.index
        rng = np.random.default_rng(self.seed)
        u = rng.uniform
        self.pitch, self.yaw = np.deg2rad([u(26., 49.), u(-8., 8.)])
        self.distance = u(.67, .91)
        self.fovy = u(43., 57.)
        f = .5 * H / np.tan(np.deg2rad(self.fovy)*.5)
        self.K = np.array([[f, 0., 319.5], [0., f, 179.5], [0., 0., 1.]])
        # At the initial optical center d(image area)/d(desk area) = f² cos(pitch)/distance².
        self.length_m = float(24.*self.distance/(f*np.sqrt(np.cos(self.pitch))))
        self.goal = np.array([6., 0.])
        self.target = np.array([u(.2, 2.55), u(-.5, 1.55), 0.])
        self.direction = rng.choice([-1, 1])
        _, _, h = self._view(0)
        self.click = h[:2, 2].copy()
        self.bounds = np.array([-u(10., 16.), u(9., 15.), -u(5., 9.), u(6., 10.)])
        if self.case == 'edge':
            self.bounds[1] = u(2.6, 5.2)
        self.props = _props(self.case, self.index, rng)
        self.surface = (('glossy', 'plain', 'stripes')[index % 3] if self.case == 'hard'
                        else ('wood', 'stone')[index % 2])
        self._shared = studio is not None
        self.studio = studio
        self._cache = {}

    def _view(self, step):
        phase = step * 2*np.pi/STEPS
        pitch, yaw = self.pitch, self.yaw
        target, distance = self.target.copy(), self.distance
        if self.case == 'camera':
            shift = self.direction*np.sin(phase)
            yaw += .15*shift
            pitch += .06*np.sin(2*phase)
            target += np.array([2.8*shift, 1.1*np.sin(2*phase), 0.])
            distance *= 1. + .09*np.sin(phase)
        right = np.array([np.cos(yaw), np.sin(yaw), 0.])
        back = np.array([np.sin(pitch)*np.sin(yaw), -np.sin(pitch)*np.cos(yaw), np.cos(pitch)])
        eye = target*self.length_m + distance*back
        cv = np.stack((right, np.cross(right, back), -back))
        h = self.K @ np.column_stack((cv[:, :2]*self.length_m, -cv@eye))
        return eye, cv, h/h[2, 2]

    def key(self, step):
        if self.case == 'camera':
            return step % STEPS
        return int(self.case == 'dynamic' and APPEAR <= step % STEPS < REMOVE)

    def truth(self, step, xy_l):
        """Analytic footprint labels include regions occluded from the current eye."""
        x, y = np.moveaxis(np.asarray(xy_l, float), -1, 0)
        left, right, near, far = self.bounds
        labels = np.array((left <= x) & (x <= right) & (near <= y) & (y <= far), np.uint8)
        if self.case != 'dynamic' or self.key(step):
            for prop in self.props:
                labels[prop.contains(x, y)] = prop.label
        return labels

    def __enter__(self):
        if self.studio is None:
            self.studio = Studio()
        if self.studio.active is not None:
            raise RuntimeError('Cannot nest scenes sharing one Studio')
        self.studio.active = self
        try:
            self._setup()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self._cache.clear()
        self.studio.active = None
        if not self._shared:
            self.studio.__exit__()
            self.studio = None

    def _setup(self):
        rng = np.random.default_rng([self.seed, 1])
        m = self.studio.model
        m.cam_fovy[0] = self.fovy
        m.tex_data[:] = _texture(rng, self.surface).ravel()
        m.mat_specular[0] = .95 if self.surface == 'glossy' else .085
        mj.mjr_uploadTexture(m, self.studio.renderer._mjr_context, 0)
        m.light_pos[0] = rng.uniform([-.7, -.65, 1.1], [.7, .55, 2.0])
        m.light_diffuse[0] = rng.uniform(.47, .76)*rng.uniform(.86, 1.07, 3)
        x0, x1, y0, y1 = self.bounds*self.length_m
        desk = m.geom('desk').id
        m.geom_pos[desk] = [(x0+x1)/2, (y0+y1)/2, -.017]
        m.geom_size[desk] = [(x1-x0)/2, (y1-y0)/2, .017]
        self._labels = np.zeros(m.ngeom+1, np.uint8)
        self._labels[desk] = 1
        m.geom_rgba[desk+1:, 3] = 0.
        for j, p in enumerate(self.props):
            g = m.geom(f'p{j}').id
            m.geom_type[g] = mj.mjtGeom.mjGEOM_CYLINDER if p.round else mj.mjtGeom.mjGEOM_BOX
            m.geom_pos[g] = np.array([p.x, p.y, (p.height+p.base)*.5])*self.length_m
            half = (p.height-p.base)*.5
            m.geom_size[g] = np.array([p.rx, half, 0.] if p.round else [p.rx, p.ry, half])*self.length_m
            m.geom_rgba[g] = [*rng.uniform(.14, .92, 3), 1.]
            self._labels[g] = p.label
        m.geom_rbound[:] = np.linalg.norm(m.geom_size, axis=1)

    def frame(self, step):
        if self.studio is None or self.studio.active is not self:
            raise RuntimeError('Call frame inside the Scene context')
        key = self.key(step)
        if key in self._cache:
            return self._cache[key]
        m, d, renderer = self.studio.model, self.studio.data, self.studio.renderer
        eye, cv, h = self._view(key)
        m.cam_pos[0] = eye
        mj.mju_mat2Quat(m.cam_quat[0], (cv.T*[1., -1., -1.]).flatten())
        if self.case == 'dynamic':
            m.geom('p0').rgba[3] = key
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera=0)
        rgb = renderer.render()
        try:
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.enable_segmentation_rendering()
            label = self._labels[renderer.render()[..., 0]]
        finally:
            renderer.disable_segmentation_rendering()
            renderer.disable_depth_rendering()
        normal = cv[:, 2].copy()
        # Exclude the vertical desk sides from the visible support label.
        yy, xx = np.ogrid[:H, :W]
        ray = normal[2]+(normal[0]*(xx-319.5)+normal[1]*(yy-179.5))/self.K[0, 0]
        label[(label == 1) & (np.abs(depth*ray+eye[2]) > 1.e-4)] = 0
        result = dict(rgb=rgb, depth=depth, K=self.K, H=h, normal=normal, label=label)
        if self.case != 'camera':
            self._cache[key] = result
        return result
