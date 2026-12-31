"""007-N desktop prototype. One local camera owner, one frame-matched Godot view."""
import argparse
from collections import Counter, deque
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter, sleep

import cv2
import numpy as np

from . import camera, localization, behavior, transport


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'runs/007_spatial_memory'
OUT = RUNS/'live_n'


def godot_bin():
    override = os.getenv('FAMILIAR_GODOT') or shutil.which('godot4') or shutil.which('godot')
    if override:
        return override
    raise RuntimeError('Set FAMILIAR_GODOT to the Godot 4 executable')


class Archive:
    """Synthetic clean desktop. A demo accepts user input, replay uses a fixed M6 route."""
    def __init__(self,clip,route):
        file = f'group_{clip:04d}.npz'
        with np.load(RUNS/'data_h/long'/file) as data:
            self.rgb = data['rgb']
            self.click = data['xy'][0]
        with np.load(RUNS/'smooth_m6/routes'/route/file) as data:
            self.positions = np.vstack([[0.,0.],data['commands'].cumsum(0)])
            self.target = data['target']
        with np.load(RUNS/'smooth_m6/pred'/route/file) as data:
            self.reference = data['D']
            self.inv = data['inv']/data['length_m']
            self.inv[:,2,:] = data['inv'][:,2,:]
        self.info = dict(source='sim',clip=clip,route=route)
        self.index = -1
        self.next = perf_counter()

    def read(self):
        sleep(max(0.,self.next-perf_counter()))
        self.index += 1
        if self.index>=len(self.rgb):
            self.index = 1
        t = perf_counter()
        self.next = max(t,self.next)+1./15
        return t,self.rgb[self.index]

    def close(self):
        pass


class DemoScene:
    """A procedural demo streams only the clean RGB plane and the initial click."""
    def __init__(self,index,camera_pass=False,world=False):
        from importlib import import_module
        if camera_pass:
            self.scene = import_module('experiments.007_spatial_memory.scene_o6').Scene6(index)
        else:
            self.scene = import_module('experiments.007_spatial_memory.scene_o').Scene(index)
        self.scene.__enter__()
        self.click = self.scene.click
        if world and self.scene.case in ('single','dynamic'):
            # Synthetic operator only. Offset the click to keep the foot clear of the cup.
            prop = self.scene.props[0]
            p = self.scene.frame(0)['H'] @ [prop.x-prop.rx-.24,prop.y+prop.ry+1.15,1.]
            self.click = p[:2]/p[2]
        self.info = dict(source='simulation',scene=index,case=self.scene.case)
        if camera_pass:
            self.info['pass'] = '007-O6'
        self.index = -1
        self.next = perf_counter()

    def read(self):
        sleep(max(0.,self.next-perf_counter()))
        self.index += 1
        rgb = self.scene.frame(self.index)['rgb']
        t = perf_counter()
        self.next = max(self.next+1./15,t) if 'pass' in self.info else t+1./15
        return t,rgb

    def close(self):
        self.scene.__exit__(None,None,None)


def screen_row(i,mode,rgb,t,epoch):
    return dict(id=i,frame_id=i,width=rgb.shape[1],height=rgb.shape[0],t=t,
                mode=mode,epoch=epoch,placed=False,visible=False,quality='ready',message='',
                label=None,label_source=None,rx=None,fps=None,motion=[0.,0.],size=24.)


class SpatialSession:
    """Coordinate capture-time geometry, the live chart and a guarded logical body."""
    views = ('rgb','depth','normal','height','walk','cloud')

    def __init__(self,opt,engine):
        from .spatial_map import SpatialMap
        from concurrent.futures import ThreadPoolExecutor
        self.engine = engine
        self.map = SpatialMap()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.generation = 0
        self.guided = opt.check_desk
        self.gap_test = getattr(opt,'check_gap',False)
        self.perspective = getattr(opt,'perspective',False)
        self.camera_trial = getattr(opt,'check_perspective',False)
        self.classic = False
        self.flat_object = getattr(opt,'flat_object','book')
        self.first_view = opt.view
        self.delay = 1./opt.hz
        self.reset()

    def reset(self):
        self.generation += 1
        if self.perspective:
            from .perspective import DeskCamera
            self.camera = DeskCamera()
        self.map.reset()
        self.view = self.first_view
        self.occlude = False
        self.latest = None
        self.ref = None
        self.times = deque(maxlen=20)
        self.last_request = -np.inf
        self.ready = False
        self.aligned = False
        self.status = '等待几何观测'
        self.source_id = 0
        self.timespan = -1.
        self.phase = ''
        self.banner = ''
        self.started = None
        self.auto_trial = self.guided
        self.accepted = False
        self.last_attempt = None

    def key(self,key):
        if key=='projection' and self.perspective:
            self.classic = not self.classic
        elif key=='view':
            self.view = self.views[(self.views.index(self.view)+1)%len(self.views)]
        elif key=='occlude':
            self.occlude = not self.occlude
        elif key=='reset':
            self.reset()
        elif key in ('home','route','auto','stop','verify','limit','move'):
            self.auto_trial = False

    def submit(self,fid,t,frame,matrix,pos):
        if self.pending is None and t-self.last_request>=self.delay-1.e-5:
            self.last_request = t
            self.pending = (self.executor.submit(self.engine.infer,frame),self.generation,
                            fid,t,frame,matrix.copy(),pos.copy())

    def place(self,fid,t,frame,local):
        self.reset()
        self.started = t
        self.submit(fid,t,frame,local.matrix(),np.zeros(2))

    @staticmethod
    def drift(previous,current,pos):
        xy = np.array([[0.,0.],pos,pos+[3.,0.],pos+[0.,3.]])
        def project(matrix):
            q = xy@matrix[:,:2].T+matrix[:,2]
            return q[:,:2]/np.maximum(.1,q[:,2:])
        return float(np.max(np.linalg.norm(project(previous)-project(current),axis=1)))

    def update(self,t,grade,local,body):
        self.accepted = False
        m = self.map
        self.last_attempt = None
        tracking = grade in ('good','fair')
        if not tracking and (self.ref is not None or
                             (self.pending and self.pending[1]==self.generation)):
            self.generation += 1
            self.ref = self.latest = None
            self.times.clear()
            self.source_id = 0
            m.reset()
        if self.pending and self.pending[0].done():
            job,generation,fid,stamp,image,matrix,pos = self.pending
            self.pending = None
            obs = job.result()
            if tracking and generation==self.generation and t-stamp<=.65:
                self.latest,self.ref = obs,(matrix,stamp,image)
                self.source_id = fid
                self.times.append(t)
                self.last_attempt = obs.ms
                self.accepted = m.update(obs.depth,obs.K,matrix,pos,stamp,obs.normal)
                if self.perspective and self.accepted:
                    self.camera.observe(stamp,matrix,obs.K,m.plane[:3])
        self.timespan = t-self.ref[1] if self.ref else -1.
        current = local.matrix()
        shift = self.drift(self.ref[0],current,body.pos) if self.ref else 0.
        self.aligned = bool(tracking and m.expire(t) and shift<24. and self.timespan<=.65)
        self.ready = bool(self.aligned and m.allow(body.pos,body.pos))
        if not tracking:
            self.status = '暂停 · 等待定位'
        elif self.ref is None:
            self.status = '正在观察脚下'
        elif self.timespan>.65 or shift>=24.:
            self.status = '等待新视角'
        elif not m.valid:
            self.status = '平面不稳 · 请重新放置'
        elif not self.ready:
            self.status = '脚下空间不足'
        else:
            self.status = '可通行'
        if self.guided:
            self.cue(t-self.started,body)
        elif self.camera_trial:
            from .perspective import prompt
            phase,self.banner = prompt(t-self.started)
            if phase!=self.phase:
                print('Camera phase',phase,round(t-self.started,2),flush=True)
            self.phase = phase

    def cue(self,elapsed,body):
        # The operator makes the physical changes. Intervals label prompts only.
        item = '钱包' if self.flat_object=='wallet' else '书本'
        phases = [(8,'empty','请保持圆圈内空旷'),(18,'add','请把杯子放在圆圈上，手移开'),
                  (37,'hold','请留着杯子，观察狐狸尝试绕行'),(48,'remove','请拿走杯子，移开手'),
                  (64,'clear','保持空旷，观察通路恢复'),(76,self.flat_object,f'请把{item}平放在圆圈上'),
                  (86,'uncover',f'请移走{item}'),(100,'pan','轻轻移动相机，始终让出生点可见')]
        if self.gap_test:
            phases = [(5,'edge_start','先保持空桌，镜头拍到右侧桌边'),
                      (21,'wide','杯子与钱包放在橙圈上下两侧，中间留出比狐狸宽的通道'),
                      (37,'narrow','将两件物品靠拢，橙圈处的缝隙比狐狸窄'),
                      (46,'clear_edge','移走两件物品，保持镜头不动'),
                      (60,'edge','观察狐狸靠近右侧桌边，按空格可停下')]
        end,phase,text = next((step for step in phases if elapsed<step[0]),
                              (phases[-1][0],'end','测试完成'))
        if phase!=self.phase:
            print('Desk phase',phase,'elapsed',round(elapsed,1),flush=True)
            if self.auto_trial and phase in ('hold','clear','edge'):
                body.key('route' if np.linalg.norm(body.pos)<.05 else 'home')
            if self.auto_trial and phase in ('remove',self.flat_object,'pan'):
                body.key('stop')
            self.phase = phase
        self.banner = f'{text}   ·   {max(0,int(np.ceil(end-elapsed)))} 秒'

    def tick(self,dt,grade,local,body):
        before = body.pos.copy()
        if self.ready:
            body.tick(dt,grade,local.footprint,allow=self.map.allow)
        else:
            body.tick(dt,'poor',local.footprint)
        target = np.zeros(2) if body.plan=='home' else body.goal
        return dict(requested=body.requested.tolist(),executed=(body.pos-before).tolist(),
                    goal=target.tolist() if body.plan in ('home','auto','route') else None,
                    contact=bool(body.contact))

    def metadata(self,row,local):
        m = self.map
        fps = (len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times)>1 else 0.
        label = self.status
        if self.ready and row.get('contact'):
            label = '前方受阻'
        row['spatial'] = dict(view=self.view if row['placed'] else 'rgb',ready=self.ready,
            age=self.timespan,fps=fps,occlusion=self.occlude,status=label,trial=self.banner)
        if self.perspective:
            self.camera_metadata(row,local)
            if row['placed'] and row['perspective']['mode']=='3d' and not m.valid:
                row['spatial']['status'] = '视角跟踪中 · 暂停移动'
        if not row['placed']:
            if self.gap_test:
                row['message'] = '预览中 · 在右侧桌边往左约 4 至 5 个身长的空地点击放置'
            return
        row.update(geo_frame=self.source_id,geo_ms=self.last_attempt,updated=self.accepted,
                   plane_ok=m.valid,reason=m.reason,phase=self.phase)
        if self.accepted:
            row.update(plane=m.plane.tolist(),unit_m=m.unit,walk_cells=int(m.walkable.sum()),
                       observed=int(m.grid[:,:,5].sum()),obstacles=int(m.grid[:,:,3].sum()))
            xy = m.center+(np.indices((96,96))[::-1].transpose(1,2,0)-48)*.25
            zone = np.linalg.norm(xy-[2.5 if self.gap_test else 3.,0.],axis=2)<=.55
            if self.gap_test:
                row['passage_clear'] = m.allow(np.array([1.,0.]),np.array([3.5,0.]))
                row['edge_path_clear'] = m.allow(np.zeros(2),np.array([6.,0.]))
            if zone.any():
                row.update(zone_occupied=float(m.grid[zone,3].mean()),
                           zone_clear=float(m.walkable[zone].mean()),zone_seen=float(m.grid[zone,5].mean()))
        if self.guided and self.view in ('rgb','walk'):
            if self.phase not in ('clear_edge','edge'):
                row['target_xy'] = local.footprint(np.array([2.5 if self.gap_test else 3.,0.]))[0].tolist()
            row['message'] = self.banner

    def camera_metadata(self,row,local):
        info = dict(mode='classic' if self.classic else 'waiting',guided=self.camera_trial)
        row['perspective'] = info
        if not row['placed']:
            row['message'] = '预览中 · 左键点击有纹理的桌面中央' + (
                '，开始 60 秒视角测试' if self.camera_trial else '放下狐狸')
            return
        result = self.camera.project(row['t'],local.matrix(),row['motion'],row['D'],
                                     row['size'],row['quality'],row.get('executed',(0.,0.)),
                                     inliers=row.get('inliers',0),age=row.get('age',0.),
                                     home=row.get('home'))
        if result is not None:
            pose,metrics = result
            info.update(metrics)
            if not self.classic:
                info['mode'] = '3d'
                row['pose3d'] = pose
        elif not self.classic and self.camera.axes is not None:
            info['mode'] = 'lost'
        if self.camera_trial and self.banner:
            row['message'] = self.banner if row['quality']!='lost' else '跟踪丢失 · 请退回初始视角'

    def display(self,rgb,meta,local):
        from . import geometry
        if not meta['placed'] or self.ref is None:
            return rgb
        m = self.map
        if self.view=='rgb':
            if self.occlude and self.ready and self.timespan<.32:
                meta['occluders'] = geometry.occluders(self.latest,m.heights,m.plane,m.unit,
                    self.ref[0],local.matrix(),meta['motion'],meta['size'])
            return rgb
        if self.view=='walk':
            small = geometry.walk_view(rgb,m.grid,m.walkable,m.center,local.matrix(),self.ready)
        else:
            small = geometry.view(self.view,self.ref[2],self.latest,m.heights)
        return cv2.resize(small,(1280,720),interpolation=cv2.INTER_LINEAR)

    def close(self):
        self.executor.shutdown(wait=True)
        self.engine.close()


class Session:
    """This parent owns the timing, controls and all transfers between feature branches."""
    def __init__(self,opt,model,space=None,shadow=None):
        from . import evaluation
        self.space = space
        self.shadow = shadow
        self.opt,self.model = opt,model
        self.rows = []
        self.recent = deque(maxlen=16)
        self.matrices = {}
        self.epoch = 0
        self.placed = False
        self.body = behavior.Body(opt.radius)
        self.grid = evaluation.GridEvaluator() if opt.grid else None
        self.quit = False
        self.said = ''
        self.until = 0.
        self.last_t = None
        self.labels = 0
        self.ack_id = 0
        self.next_route = 3. if opt.check_routes else None
        self.trials = 0
        self.trial_start = None

    def say(self,text):
        self.said,self.until = text,perf_counter()+2.

    def place(self,frame,xy,t,fid=1):
        self.body = behavior.Body(self.body.limit)
        if self.shadow:
            self.shadow.reset()
            self.said = ''
        if self.opt.check_routes and self.trial_start is None:
            self.trial_start = t
            print('Operator start',self.opt.seconds,'seconds',flush=True)
        self.epoch += 1
        self.model.reset(frame,xy,t)
        if self.space:
            self.space.place(fid,t,frame,self.model)
            if getattr(self.opt,'soak',False):
                self.body.key('auto')
        self.placed = True
        if self.grid:
            self.grid.reset()
            self.grid.update(frame,xy,[0.,0.],self.epoch)
        self.last_t = t
        print('Placement',self.epoch,xy,'reference candidates',self.model.texture,flush=True)

    def event(self,e,received_at=None):
        typ = e.get('type')
        fid = int(e.get('id',0))
        row = self.rows[fid-1] if 0<fid<=len(self.rows) else None
        if typ=='ack':
            if row is not None:
                row.update(rx=e['received'],fps=e.get('fps'))
                self.ack_id = fid
            return
        if typ=='key' and e.get('key')=='quit':
            self.quit = True
            return
        if typ=='key' and e.get('key')=='stop':
            self.next_route = None
        if self.space and self.space.camera_trial and (
                typ=='move' or (typ=='key' and e.get('key') in ('auto','home','limit','route'))):
            return
        if self.space and self.placed and typ in ('key','move'):
            self.space.key(e.get('key','move'))
        if self.opt.mode=='replay':
            return
        if self.shadow and typ in ('move','key'):
            if typ=='move':
                if self.placed:
                    self.shadow.move(float(e['dx']),float(e['dy']))
                return
            if e.get('key') in ('auto','home','limit','route'):
                return
            if self.placed:
                self.shadow.key(e.get('key'))
        if typ=='place':
            xy = [float(e['x']),float(e['y'])]
            if not (0<=xy[0]<640 and 0<=xy[1]<360):
                return
            images = [x for x in self.recent if x[0]>=fid]
            if not images or images[0][0]!=fid or (self.shadow and (
                    row is None or row['epoch']!=self.epoch or images[-1][1]-images[0][1]>.5)):
                self.say('画面已更新，请重新点击')
                return
            self.place(images[0][2],xy,images[0][1],fid)
            if self.shadow and self.shadow.fusion and self.opt.mode=='live' and received_at is not None:
                # Keep the image timestamp for geometry. Start the trial only
                # when the operator's click arrives, even on a lagging preview.
                self.space.started = received_at
            for _,stamp,frame in images[1:]:
                self.model.observe(frame,stamp)
                self.model.locate(self.body.pos)
                self.last_t = stamp
        elif typ=='key':
            key = e.get('key')
            if key=='reset':
                self.placed = False
                self.body = behavior.Body(self.body.limit)
                if self.shadow:
                    self.shadow.reset()
                    self.recent.clear()
            elif key in ('auto','limit','home','route','stop','verify'):
                self.body.key(key)
                if key=='limit':
                    self.say('活动半径  '+(str(self.body.limit)+' L' if self.body.limit else '不限 · 调试'))
        elif typ=='move':
            self.body.move(float(e['dx']),float(e['dy']))
        elif typ=='polygon' and self.placed:
            points = e.get('points',[])
            if not points:
                self.body.set_polygon([])
                self.say('已清除活动区')
            elif fid in self.matrices and row is not None and row['epoch']==self.epoch:
                try:
                    valid = self.body.set_polygon(localization.inverse_points(self.matrices[fid],points))
                except (ValueError,np.linalg.LinAlgError):
                    valid = False
                self.say('已设置活动区' if valid else '请画凸多边形，围住出生点与宠物并留出余量')
            else:
                self.say('活动区已过期，请重画')
        elif typ=='check' and row is not None and row['placed']:
            if np.linalg.norm(row['motion'])>.01:
                self.say('按 H 回到出生点后再标注')
            elif self.grid is None and row.get('label') is None:
                row.update(label=[float(e['x']),float(e['y'])],label_source='manual',
                           overlays_hidden=e.get('clean'))
                self.labels += 1
                self.say(f'已记录第 {self.labels} 个出生点标注')
                print('Independent check',fid,'D',round(float(np.linalg.norm(
                      np.subtract(row['D'],row['label']))),2),'px',flush=True)

    def _shadow_capture(self):
        """Join the exact frame, chart, geometry and numeric state by capture ID."""
        space = self.space
        if not self.placed or not space.aligned or space.ref is None:
            return None
        fid = space.source_id
        state = self.rows[fid-1]
        # A click can initialize the guard from the preview. Q only predicts
        # on frames captured after that click, from the same placement.
        if (not state['placed'] or state['epoch']!=self.epoch or not state['visible']
                or state['quality'] not in ('good','fair')):
            return None
        chart,stamp,image = space.ref
        if state['t']!=stamp:
            raise RuntimeError('Geometry capture and pose timestamps differ')
        previous = self.shadow.source_id
        blocked = bool(previous and any(r.get('contact') for r in self.rows[previous:fid]))
        return state,image,space.latest,chart,blocked

    def process(self,t,rgb,source):
        mode = self.opt.mode
        i = len(self.rows)+1
        frame = cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA) if rgb.shape[1]!=640 else rgb
        self.recent.append((i,t,frame))
        first = i==1 and mode!='live'
        if first:
            self.place(frame,source.click.tolist(),t)
            if mode=='demo' and not getattr(self.opt,'perspective',False):
                self.body.key('route' if self.space else 'auto')
        dt = max(0.,t-self.last_t) if self.last_t is not None else 0.
        self.last_t = t
        row = screen_row(i,mode,rgb,t,self.epoch)
        local,body = self.model,self.body
        if self.opt.check_routes and self.trial_start is None:
            row['message'] = '预览中 · 调整好镜头后，在桌面中央左键点击一次，开始 6 L 和 8 L 往返'
        if not self.placed and perf_counter()<self.until:
            row['message'] = self.said
        if self.next_route is not None and self.trial_start is not None and t-self.trial_start>=self.next_route:
            if self.placed and body.plan=='idle' and np.linalg.norm(body.pos)<1.e-5:
                body.limit = (6,8)[self.trials%2]
                body.key('route')
                self.trials += 1
                self.next_route = t-self.trial_start+30.
                if self.next_route+18.>self.opt.seconds:
                    self.next_route = None
                print('Fixed camera trial',self.trials,body.limit,'L',flush=True)
            elif not self.placed or body.plan not in ('route','home'):
                self.next_route = None
        if self.placed:
            if not first:
                grade = local.observe(frame,t)
                if self.space:
                    self.space.update(t,grade,local,body)
                if mode=='replay':
                    current = source.positions[source.index]
                    step = current-body.pos
                    body.speed = float(np.linalg.norm(step))*15
                    if body.speed>1.e-5:
                        diff = local.footprint(current)[0]-local.footprint(body.pos)[0]
                        body.heading = float(np.arctan2(diff[1],diff[0]))
                    body.pos = current.copy()
                    body.action = 'walk' if body.speed>1.e-5 else 'idle'
                elif self.space:
                    if self.shadow:
                        direction = self.shadow.controls(t,t-self.space.started,grade)
                        body.move(*direction)
                    row.update(self.space.tick(dt,grade,local,body))
                else:
                    body.tick(dt,grade,local.footprint)
                local.locate(body.pos)
            row.update(local.latest)
            grade = row['quality']
            show = grade!='lost' and behavior.fits([row['x'],row['y']],row['size'])
            message = body.note
            if grade=='lost':
                message = '跟踪丢失 · 请恢复视角或重新点击'
            elif not show:
                message = '靠近画面边缘 · 请调整视角'
            elif grade=='poor':
                message = ('原视角匹配中断 · 已暂停，请慢慢转回放置时的角度'
                           if row['age']>5 else '参考不足 · 已暂停，请让出生点远离边缘并保持清晰')
            row.update(placed=True,visible=bool(show),motion=body.pos.tolist(),
                limit=body.limit,distance=float(np.linalg.norm(body.pos)),heading=body.heading,
                speed=body.speed,state=body.action,auto=body.plan=='auto',plan=body.plan,
                polygon=local.overlay(body.polygon),ring=local.overlay(body.ring(grade)),
                message=message)
            if mode=='replay':
                row.update(label=source.target[source.index].tolist(),label_source='sim',
                           grid_inv=source.inv[source.index].tolist(),
                           replay_delta=float(np.linalg.norm(source.reference[source.index]-row['D'])))
            if self.grid:
                row.update(self.grid.update(frame,local.click.tolist(),body.pos.tolist(),self.epoch))
                if self.grid.basis is None:
                    row['message'] = '未识别标定纸 · 请完整拍到纸张，再点击纸内放置'
                elif row['label'] is None:
                    row['message'] = '标定纸或目标超出测量范围'
                elif not message:
                    row['message'] = '评估标定纸已识别 · 已记录独立参考位置'
            if not self.rows or self.epoch!=self.rows[-1]['epoch']:
                row['placement_xy'] = local.click.tolist()
            if self.said and perf_counter()<self.until:
                row['message'] = self.said
            elif self.trial_start is not None and not row['message']:
                remaining = max(0,int(np.ceil(self.opt.seconds-(t-self.trial_start))))
                row['message'] = f'固定机位测试 · 请保持相机静止 · 剩余 {remaining} 秒'
            self.matrices[i] = local.matrix()
            if len(self.matrices)>32:
                self.matrices.pop(next(k for k in self.matrices if k!=self.ack_id))
        self.rows.append(row)
        if self.space:
            if self.placed and row['quality'] in ('fair','good'):
                self.space.submit(i,t,frame,local.matrix(),body.pos)
            self.space.metadata(row,local)
            if self.shadow:
                capture = self._shadow_capture() if self.shadow.fusion else None
                self.shadow.metadata(row,frame,local.matrix() if self.placed else None,capture)
                if self.said and perf_counter()<self.until:
                    row['message'] = self.said
            if self.placed and getattr(self.opt,'soak',False):
                seconds = max(0,int(np.ceil(self.opt.seconds-(t-self.space.started))))
                row['spatial']['trial'] = f'稳定性测试 · 剩余 {seconds//60:02d}:{seconds%60:02d} · Q 退出'
        ui = {k:v for k,v in row.items() if k not in ('grid_inv','label','label_source','A','W','D')}
        for k in ('points','ring','polygon'):
            row.pop(k,None)
        return ui

    def save(self,folder,info,link,success):
        from .evaluation import evaluate
        rows = self.rows
        if self.shadow and self.shadow.fusion:
            # R abandons a Q trial. Never count preview or abandoned frames
            # toward the 60 s elapsed time, frame rate or shadow metrics.
            rows = [r for r in rows if r['placed'] and r['epoch']==self.epoch] if self.placed else []
        elif self.space:
            rows = rows[next((i for i,r in enumerate(rows) if r['placed']),len(rows)):]
        if not rows:
            return
        with (folder/'frames.jsonl').open('w',encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row,separators=(',',':'),allow_nan=False,ensure_ascii=False)+'\n')
        mismatches = link.mismatches if link and link.acks else None
        scores = evaluate(rows,completed=success,mismatches=mismatches)
        dt = rows[-1]['t']-rows[0]['t']
        summary = dict(source=info,frames=len(rows),elapsed=dt,completed=success,
                       fixed_trials=self.trials,
                       trial_seconds=None if self.trial_start is None else rows[-1]['t']-self.trial_start,
                       processed_fps=(len(rows)-1)/dt if dt else None,
                       acked=link.acks if link else 0,mismatches=mismatches,placements=self.epoch,
                       quality=dict(Counter(r['quality'] for r in rows)),labels=sum(r['label'] is not None for r in rows),
                       replay_max_px=max((r.get('replay_delta',0.) for r in rows),default=0.) if self.opt.mode=='replay' else None)
        if self.space:
            from .evaluation import spatial_scores
            scores['spatial'] = spatial_scores(rows)
            if self.space.perspective:
                from .perspective import summarize
                scores['perspective'] = summarize(rows)
            if self.shadow:
                scores['world'] = self.shadow.summarize(rows)
            elapsed = None if self.space.started is None else rows[-1]['t']-self.space.started
            # Compare absolute deadlines, so a 60.0 s trial starting at e.g.
            # 4.1 s does not lose a frame to cancellation in 64.1 - 4.1.
            summary.update(acked=sum(r['rx'] is not None for r in rows),
                           trial_seconds=elapsed,
                           trial_completed=bool(success and elapsed is not None and
                               rows[-1]['t']>=self.space.started+getattr(self.opt,'seconds',0.)),
                           moge_peak_mib=self.space.engine.peak,
                           tracker_peak_mib=localization.torch.cuda.max_memory_allocated()/2**20)
        (folder/'results.json').write_text(json.dumps(dict(summary=summary,evaluation=scores),
                         allow_nan=False,indent=2,ensure_ascii=False),encoding='utf-8')
        print('Finished',summary,folder,flush=True)


def run(opt):
    base = RUNS/'live_o' if opt.spatial else OUT
    if opt.perspective:
        base = RUNS/'live_o6'
    if opt.world:
        base = RUNS/('world_q/live' if opt.world_q else 'world_p/live')
    folder = base/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(exist_ok=False,parents=True)
    print('Session',folder,'Loading frozen M6-D',flush=True)
    session = Session(opt,localization.Localizer())
    proc = link = source = log = None
    completed = False
    try:
        if opt.world:
            from .shadow_p import Shadow
            if opt.world_q:
                from .world_q import Player
                from .fusion_q import pack
                print('Loading frozen 007-Q-C shadow predictor',flush=True)
                session.shadow = Shadow(Player(),opt.check_world,fusion=pack)
            else:
                from .world_p import WorldPlayer
                print('Loading frozen 007-P shadow predictor',flush=True)
                session.shadow = Shadow(WorldPlayer(),opt.check_world)
        if opt.spatial:
            from .geometry import Geometry
            print('Loading frozen MoGe-2 Small',flush=True)
            session.space = SpatialSession(opt,Geometry())
            if opt.perspective and opt.mode=='demo':
                # Synthetic-only warmup keeps the initial still frames for measurement.
                session.space.engine.infer(np.zeros((360,640,3),np.uint8))
        if not opt.no_display:
            link = transport.Link(opt.port)
            cmd = [godot_bin(),'--path',str(ROOT/'godot'),'--log-file',str(folder/'godot.log'),
                   '--max-fps','60','--','--port',str(link.port)]
            if opt.capture:
                cmd += ['--capture-path',str(folder/'preview.png'),'--capture-id','35']
            log = (folder/'console.log').open('w',encoding='utf-8')
            proc = subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            link.connect()
        if opt.mode=='live':
            source = camera.Camera(opt.camera)
        elif opt.scene is not None:
            source = DemoScene(opt.scene,opt.perspective and not opt.world,opt.world)
        else:
            source = Archive(opt.clip,opt.route)
        print('Ready',source.info,flush=True)
        begin = perf_counter()
        preview_since = begin
        while True:
            t,rgb = source.read()
            if link:
                for event in link.drain():
                    session.event(event,t)
                if session.quit or link.closed.is_set() or proc.poll() is not None:
                    completed = session.quit or proc.poll()==0
                    break
            meta = session.process(t,rgb,source)
            if link:
                if session.space:
                    rgb = session.space.display(rgb,meta,session.model)
                # Exercise the same 720p display packet even on 360p simulation clips.
                if meta['width']!=1280:
                    rgb = cv2.resize(rgb,(1280,720),interpolation=cv2.INTER_LINEAR)
                    meta.update(width=1280,height=720)
                session.rows[-1]['submitted'] = link.present(meta,rgb)
            else:
                session.rows[-1]['submitted'] = False
            if len(session.rows)%150==0:
                print('Progress',len(session.rows),meta['quality'],session.epoch,session.labels,flush=True)
            start = session.trial_start if opt.check_routes else begin
            if session.space and (opt.mode=='live' or opt.perspective):
                start = session.space.started
            if start is not None and opt.world_q:
                preview_since = t
            if start is None and t-preview_since>180.:
                print('Preview timed out without operator start')
                break
            if (opt.seconds and start is not None and t>=start+opt.seconds) or (opt.mode=='replay' and source.index==len(source.rgb)-1):
                completed = True
                break
    except KeyboardInterrupt:
        print('Stopped by operator')
    finally:
        if source:
            source.close()
        if link:
            link.free.wait(.35)
            for event in link.drain():
                if event.get('type') in ('ack','check'):
                    session.event(event)
            link.close()
        if proc and proc.poll() is None:
            try:
                proc.wait(.4)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(4)
        if log:
            log.close()
        if session.space:
            session.space.close()
        if source:
            session.save(folder,source.info,link,completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('live','demo','replay'),default='live')
    parser.add_argument('--camera',default=camera.NAME)
    parser.add_argument('--clip',type=int,default=6)
    parser.add_argument('--scene',type=int,help='Procedural 007-O demo index from 0 to 255')
    parser.add_argument('--route',choices=('r4','r6','r8','free','free_visible'),default='r6')
    parser.add_argument('--radius',type=int,choices=(0,4,6,8),default=6)
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--seconds',type=float,default=0.)
    parser.add_argument('--capture',action='store_true',help='Save one synthetic preview')
    parser.add_argument('--grid',action='store_true')
    parser.add_argument('--check-routes',action='store_true',help='Fixed live camera. Repeat 6 and 8 L out-and-back checks.')
    parser.add_argument('--no-display',action='store_true')
    parser.add_argument('--spatial',action='store_true',help='007-O frozen geometry and local walk constraints')
    parser.add_argument('--perspective',action='store_true',help='007-O6 calibrated 3D viewer, C to compare')
    parser.add_argument('--check-perspective',action='store_true',help='Guided 60 s live camera pass after click')
    parser.add_argument('--world',action='store_true',help='007-P body-relative controls and shadow predictions')
    parser.add_argument('--check-world',action='store_true',help='Guided 60 s live turns and cup prompts after click')
    parser.add_argument('--world-q',action='store_true',help='007-Q-C aligned RGB and geometry shadow predictions')
    parser.add_argument('--check-world-q',action='store_true',help='007-Q-C guided 60 s check after operator placement')
    parser.add_argument('--check-desk',action='store_true',help='Guided 100 second desk test after placement')
    parser.add_argument('--check-gap',action='store_true',help='Guided 60 second gap and edge check')
    parser.add_argument('--flat-object',choices=('book','wallet'),default='book')
    parser.add_argument('--soak',action='store_true',help='15 minute wander check after a live placement')
    parser.add_argument('--hz',type=int,choices=(3,4,5),default=5)
    parser.add_argument('--view',choices=SpatialSession.views,default='rgb')
    opt = parser.parse_args()
    if opt.check_gap:
        opt.check_desk = True
    if opt.world_q or opt.check_world_q:
        if opt.world or opt.check_world:
            parser.error('Choose either the 007-P or 007-Q viewer')
        opt.world_q = opt.world = True
        opt.check_world = opt.check_world_q
    if opt.check_world:
        if opt.mode!='live' or opt.view!='rgb':
            parser.error('The world check requires a live RGB preview')
        opt.world,opt.seconds = True,60.
    if opt.world:
        if opt.check_perspective:
            parser.error('Run the world check separately from the camera check')
        opt.perspective = True
        if opt.mode=='demo' and opt.scene is None:
            opt.scene = 38
    if opt.check_perspective:
        if opt.mode!='live' or opt.view!='rgb':
            parser.error('The camera check requires a live RGB preview')
        opt.perspective,opt.seconds = True,60.
    if opt.perspective:
        if opt.check_desk or opt.soak or opt.check_routes or opt.grid or opt.mode=='replay':
            parser.error('Run perspective independently from other operator checks')
        opt.spatial = True
        if opt.mode=='demo' and not opt.world:
            opt.scene = 0 if opt.scene is None else opt.scene
            if not 0<=opt.scene<8:
                parser.error('O6 supports camera passes 0 to 7')
    if opt.soak:
        if opt.mode!='live' or opt.check_routes or opt.check_desk:
            parser.error('Use --soak on its own with the live viewer')
        opt.spatial,opt.seconds = True,900.
    if opt.scene is not None and (opt.mode!='demo' or not 0<=opt.scene<256):
        parser.error('--scene requires --mode demo and an index in [0,255]')
    if opt.check_desk:
        if opt.mode!='live' or opt.check_routes:
            parser.error('The guided desk check requires live operator placement')
        opt.spatial,opt.seconds = True,60. if opt.check_gap else 100.
    if opt.spatial and (opt.check_routes or opt.mode=='replay'):
        parser.error('Use --check-desk or --mode demo with spatial mode')
    if opt.mode=='live' and opt.capture:
        parser.error('Capture is available for synthetic previews only')
    if opt.mode!='live' and opt.grid:
        parser.error('Grid checks are for live trials only')
    if opt.check_routes:
        if opt.mode!='live' or opt.seconds<=0:
            parser.error('Fixed camera checks require live mode and a positive duration')
    if opt.mode=='live' and opt.no_display:
        parser.error('Live sessions require a preview window and operator placement')
    if opt.mode=='replay':
        opt.radius = {'r4':4,'r6':6,'r8':8}.get(opt.route,0)
    if opt.no_display and opt.mode!='replay' and not opt.seconds:
        parser.error('Headless checks require --seconds')
    run(opt)


if __name__=='__main__':
    main()
