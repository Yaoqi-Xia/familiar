"""007-P and 007-Q shadow playback. Players have no access to movement controls."""
from math import cos, sin, pi
from time import perf_counter

import numpy as np


TURN = pi/12
PERIOD = .2
STEPS = 4
# The first four rows are the directions shown in Godot, in body coordinates.
COMMANDS = ((0.,.25,0.),(-.25,0.,0.),(.25,0.,0.),(0.,-.25,0.),
            (0.,0.,TURN),(0.,0.,-TURN),(0.,0.,0.))
# Each cue lasts until the listed elapsed time. Times describe prompts, never object labels.
CUES = (
    (6, 'empty', 0, '桌面保持空旷，请固定镜头'),
    (12, 'left', 90, '观察狐狸原地左转 90°'),
    (18, 'right', -90, '观察狐狸转向右侧'),
    (24, 'return', 0, '狐狸回正，请准备空杯'),
    (34, 'place', 0, '把空杯放在橙圈上，杯沿靠近狐狸，手移开'),
    (44, 'hold', 0, '保留杯子，观察前进时的碰撞预测'),
    (52, 'remove', 0, '请移走杯子和手，镜头保持不动'),
    (60, 'clear', 0, '桌面保持空旷，观察预测是否恢复'),
    (60, 'end', 0, '测试完成'),
)


def axes(theta):
    c,s = cos(theta),sin(theta)
    return np.array([[c,-s],[s,c]])


def wrap(a):
    return (a+pi)%(2*pi)-pi


def project(matrix,xy):
    points = xy@matrix[:,:2].T+matrix[:,2]
    return (points[...,:2]/np.maximum(.01,points[...,2:])).tolist()


class Shadow:
    """Own the body angle, never the body position. A trial only turns in place."""
    def __init__(self,player,guided=False,fusion=None):
        self.player = player
        self.guided = guided
        self.fusion = fusion
        self.reset()

    def reset(self):
        self.theta = pi
        self.manual = np.zeros(2)
        self.turn = 0.
        self.scripted = self.guided
        self.phase = ''
        self.banner = ''
        self.turn_at = None
        self.drop_through = 0
        self._forget()

    def _forget(self):
        self.player.reset()
        self.last = None
        self.next = None
        self.previous = None
        self.source_id = 0
        self.peak = None
        self.blocked = False

    def key(self,key):
        if key in ('stop','verify'):
            self.manual[:] = 0.
            self.turn = 0.
        if key in ('turn_left','turn_right','stop'):
            self.scripted = False
            self.turn = {'turn_left':TURN,'turn_right':-TURN}.get(key,0.)

    def move(self,dx,dy):
        if not self.guided and np.isfinite([dx,dy]).all():
            self.manual[:] = dx,dy

    def due(self,t):
        return self.next is None or t>=self.next-1.e-6

    def controls(self,t,elapsed,quality):
        if self.guided:
            end,self.phase,degrees,text = next((p for p in CUES if elapsed<p[0]),CUES[-1])
            if self.scripted:
                self.turn = float(np.clip(wrap(pi+np.deg2rad(degrees)-self.theta),-TURN,TURN))
            elif self.phase in ('left','right','return'):
                text = '手动朝向 · Z 左转，X 右转'
            self.banner = f'{text}    ·    {max(0,int(np.ceil(end-elapsed)))} 秒'
        if quality not in ('good','fair'):
            self.manual[:] = 0.
            self.turn = 0.
        # The Q display and turn clock run independently of asynchronous MoGe.
        due = self.due(t) if self.fusion is None else self.turn_at is None or t>=self.turn_at-1.e-6
        if due:
            self.theta = pi+wrap(self.theta+self.turn-pi)
            self.turn = 0.
            self.turn_at = (self.turn_at if self.turn_at is not None and t-self.turn_at<PERIOD/2 else t)+PERIOD
        return axes(self.theta)@self.manual

    def _predict(self,info,image,matrix,pos,t,blocked):
        prev = np.zeros(3)
        if self.previous is not None:
            p = self.previous
            prev[:2] = axes(p[2]).T@(pos[:2]-p[:2])
            prev[2] = wrap(pos[2]-p[2])
            # Two captures can straddle several body ticks. Never pass such
            # a jump as a single training-range action to the Q memory.
            if self.fusion and (np.linalg.norm(prev[:2])>.25001 or abs(prev[2])>TURN+1.e-5):
                self._forget()
                info['history_skipped'] = True
                blocked = False
                prev.fill(0.)
        sequences = np.repeat(np.asarray(COMMANDS,dtype=np.float32)[:,None],STEPS,axis=1)
        start = perf_counter()
        pred = np.asarray(self.player.forecast(image,matrix,pos,prev,blocked,True,sequences))
        ms = (perf_counter()-start)*1000
        if pred.shape!=(len(COMMANDS),STEPS,5) or not np.isfinite(pred).all():
            raise ValueError('Expected seven finite rollouts of four steps and width five')
        self.peak = pred[:4,:,3:].max(axis=1).tolist()
        self.last = t
        self.previous = pos
        info.update(fresh=True,ms=ms,prev=prev.tolist(),blocked=blocked,pred=pred[:,0].tolist())

    def _fused(self,info,capture):
        if capture is None:
            if self.last is not None:
                self._forget()
            return
        source,image,observation,chart,blocked = capture
        fid = source['id']
        if fid<=self.drop_through:
            return
        # A rejected or consumed capture must never be offered to the GRU again,
        # even when the same camera reference is later considered aligned.
        self.drop_through = fid
        pose = np.array([*source['motion'],source['world']['theta']])
        start = perf_counter()
        packed = self.fusion(image,observation,chart)
        if not packed[...,9].any():
            self._forget()
            return
        info.update(pack_ms=(perf_counter()-start)*1000,source_phase=source['phase'],
                    source_pose=pose.tolist(),source_t=source['t'])
        self._predict(info,packed,chart,pose,source['t'],blocked and self.previous is not None)
        self.source_id = fid

    def metadata(self,row,rgb,matrix,capture=None):
        info = dict(guided=self.guided,fresh=False)
        row['world'] = info
        if self.fusion:
            info.update(model='Q-C',show_scores=False)
        if not row['placed']:
            row['message'] = ('预览中 · 固定镜头，桌面中央下方留空，左键选出生点开始 60 秒测试'
                              if self.guided else '预览中 · 左键点击有纹理的桌面，放下狐狸后开始预测')
            return
        yaw = wrap(pi+self.theta)
        info.update(theta=self.theta,yaw=yaw,scripted=self.scripted)
        # Both render paths use the same heading, independent of translation and camera motion.
        row['heading'] = pi/2-yaw
        if 'pose3d' in row:
            row['pose3d']['yaw'] = yaw
        if self.guided:
            row['phase'] = self.phase
            row['spatial']['trial'] = self.banner
        if row['quality'] not in ('good','fair') or not row['visible']:
            if self.fusion:
                self.drop_through = row['id']
            if self.last is not None:
                self._forget()
            return
        pos = np.array([*row['motion'],self.theta])
        if self.guided and self.phase in ('place','hold','remove') and row['spatial']['view']=='rgb':
            row['target_xy'] = project(matrix,pos[:2]+axes(self.theta)@[0.,1.25])
        t = row['t']
        if self.last is not None and t-self.last>.65:
            self._forget()
        if self.fusion:
            self._fused(info,capture)
            if self.last is None:
                return
            # Keep the numeric prediction, but hide arrows during turns or long delays.
            info.update(source_id=self.source_id,show_scores=bool(t-self.last<=.45 and
                        abs(wrap(pos[2]-self.previous[2]))<1.e-5 and
                        np.linalg.norm(pos[:2]-self.previous[:2])<=.25))
        else:
            self.blocked |= bool(row.get('contact'))
            if self.due(t):
                self._predict(info,rgb,matrix,pos,t,self.blocked)
                # Keep a 5 Hz clock across non-integral display rates and skip missed slots.
                self.next = (self.next if self.next is not None and t-self.next<PERIOD/2 else t)+PERIOD
                self.blocked = False
        # Project command directions, not untrusted predicted positions. Godot scales the glyphs.
        vectors = np.asarray(COMMANDS[:4])[:,:2]@axes(self.theta).T
        info.update(peak=self.peak,age=t-self.last,
                    arrows=project(matrix,pos[:2]+vectors))

    @staticmethod
    def summarize(rows):
        # Exclude abandoned placements and repeated display frames between model calls.
        epoch = rows[-1]['epoch']
        active = [r for r in rows if r['epoch']==epoch and r['placed']]
        fresh = [r for r in active if r['world']['fresh']]
        totals = dict(steps=len(fresh),commands=COMMANDS,horizon=STEPS,phases={})
        if active and active[0]['world'].get('model')=='Q-C':
            totals.update(model='Q-C',
                unique_sources=len({r['world']['source_id'] for r in fresh}),
                frames_with_scores=sum(r['world']['show_scores'] for r in active),
                history_skipped=sum(r['world'].get('history_skipped',False) for r in fresh))
        if not fresh:
            return totals
        times = np.array([r['world']['ms'] for r in fresh])
        ticks = np.diff([r['t'] for r in fresh])
        totals.update(hz=float(1/np.mean(ticks)) if len(ticks) else None,
                      mean_ms=float(times.mean()),p95_ms=float(np.percentile(times,95)),
                      max_distance_L=max(r['distance'] for r in active),
                      overrides=sum(not r['world']['scripted'] for r in fresh if r['world']['guided']))
        if 'model' in totals:
            capture_age = [1000*r['world']['age'] for r in fresh]
            totals.update(p95_pack_ms=float(np.percentile(
                [r['world']['pack_ms'] for r in fresh],95)),
                p95_capture_age_ms=float(np.percentile(capture_age,95)))
        def at_capture(r):
            return r['world'].get('source_phase',r['phase'])
        for phase in dict.fromkeys(map(at_capture,fresh)):
            samples = [r['world'] for r in fresh if at_capture(r)==phase]
            pred = np.array([v['pred'] for v in samples])
            peak = np.array([v['peak'] for v in samples])
            last = samples[-1]
            yaw = wrap(pi+last['source_pose'][2]) if 'source_pose' in last else last['yaw']
            totals['phases'][phase or 'manual'] = dict(
                steps=len(samples),last_heading_deg=float(np.rad2deg(yaw)),
                forward_contact=float(np.median(pred[:,0,3])),
                forward_edge=float(np.median(pred[:,0,4])),
                forward_peak_contact=float(np.median(peak[:,0,0])),
                forward_peak_edge=float(np.median(peak[:,0,1])),
                turn_mae_deg=float(np.rad2deg(abs(pred[:,4:6,2]-[TURN,-TURN])).mean()))
        return totals
