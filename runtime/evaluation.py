"""007-N. Independent geometry, display telemetry and evidence-aware evaluation.

No returned value is an input to the runtime estimator. The optional marker
board is visible in the RGB image and changes the tracking texture. Keep its
results separate from natural-desk manual checks. Never persist a camera frame.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


ARMS = ('A','W','D')
ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT/'runs'/'007_spatial_memory'/'live_n'/'evaluation_grid.svg'
CENTER = np.array([319.5,179.5])
UNIT_PX = 24.
# A4 landscape in mm. Desk +X is right and +Y points to the far edge.
MARKERS = {j*6+i: np.array([(i-2.5)*46.,(1.5-j)*48.]) for j in range(4) for i in range(6)}
CORNERS = np.array([[-18.,18.],[18.,18.],[18.,-18.],[-18.,-18.]])
EPS = 1.e-5


@lru_cache(None)
def _dictionary():
    from cv2 import aruco
    return aruco.getPredefinedDictionary(aruco.DICT_4X4_50)


def write_board(path=BOARD):
    """Write an A4 landscape SVG. Print at actual size and keep the sheet flat."""
    from cv2 import aruco
    path = Path(path)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 297 210">',
           '<rect width="297" height="210" fill="white"/>',
           '<text x="148.5" y="10" font-family="sans-serif" font-size="3.5" text-anchor="middle">FAMILIAR   /   007N      +Y   FAR EDGE</text>',
           '<path d="M145.5 105h6 M148.5 102v6" stroke="black" stroke-width=".45"/>',
           '<text x="148.5" y="202" font-family="sans-serif" font-size="3" text-anchor="middle">A4   /   100%      MARKER 36 mm      +X RIGHT</text>']
    for ident,(x,y) in MARKERS.items():
        bits = aruco.generateImageMarker(_dictionary(),ident,6)
        path_d = ''.join(f'M{c*6} {r*6}h6v6h-6z' for r,c in zip(*np.where(bits==0)))
        svg.append(f'<path transform="translate({130.5+x} {87-y})" d="{path_d}"/>')
    svg.append('</svg>')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(svg),encoding='utf-8')
    return path


def _project(h, p):
    q = np.asarray(h,float)@np.r_[p,1.]
    if not np.isfinite(q).all() or abs(q[2])<1.e-9:
        raise ValueError('Undefined planar projection')
    return q[:2]/q[2]


@lru_cache(None)
def _detector():
    from cv2 import aruco
    options = aruco.DetectorParameters()
    options.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return aruco.ArucoDetector(_dictionary(),options)


def evaluate_grid(rgb):
    """Estimate board mm to RGB pixels. Reject small or nearly collinear support."""
    import cv2
    if rgb.shape!=(360,640,3) or rgb.dtype!=np.uint8:
        raise ValueError('Grid evaluation expects 640 x 360 uint8 RGB')
    corners,ids,_ = _detector().detectMarkers(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    if ids is None:
        return None
    points, pixels, used = [],[],set()
    for marker,index in zip(corners,ids.ravel(),strict=True):
        if index not in MARKERS:
            continue
        if index in used:
            return None
        used.add(index)
        points.extend(MARKERS[index]+CORNERS)
        pixels.extend(marker.reshape(4,2))
    if len(used)<4:
        return None
    src,dst = np.asarray(points,float),np.asarray(pixels,float)
    h,mask = cv2.findHomography(src,dst,cv2.RANSAC,2.)
    if h is None:
        return None
    # Refine with complete, consistent markers distributed in both board axes.
    keep = np.repeat(mask.reshape(-1,4).all(1),4)
    if keep.sum()<16:
        return None
    support = cv2.convexHull(src[keep].astype('f'))
    if cv2.contourArea(support)<.2*297*210:
        return None
    h,_ = cv2.findHomography(src[keep],dst[keep],0)
    if h is None or not np.isfinite(h).all() or np.linalg.det(h)>=-1.e-8:
        return None
    q = np.column_stack([src[keep],np.ones(keep.sum())])@h.T
    if (q[:,2]<=0).any() or np.max(np.linalg.norm(q[:,:2]/q[:,2:]-dst[keep],axis=1))>2.5:
        return None
    return h


class GridEvaluator:
    """One placement per epoch. Only the actual placement frame may set origin and scale."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.epoch = self.basis = None

    def update(self, rgb, click, motion, epoch):
        """Return a label and an inverse map from pixels to desk coordinates in L."""
        first = self.epoch!=epoch
        if first:
            self.epoch,self.basis = epoch,None
        empty = dict(label=None,label_source='grid',grid_inv=None)
        if not first and self.basis is None:
            return empty
        h = evaluate_grid(rgb)
        if h is None:
            return empty
        try:
            inv = np.linalg.inv(h)
            if first:
                home = _project(inv,click)
                center = _project(inv,CENTER)
                if np.any(np.abs(home)>[148.5,105.]) or np.any(np.abs(center)>[148.5,105.]):
                    return empty
                depth = h[2]@np.r_[center,1.]
                if depth<=0:
                    return empty
                # Area-equivalent diameter of one L at the first optical center.
                length = UNIT_PX/np.sqrt(abs(np.linalg.det(h))/depth**3)
                self.basis = np.array([[length,0.,home[0]],[0.,length,home[1]],[0.,0.,1.]])
            point = _project(self.basis,motion)
            px = _project(h,point)
            if np.any(abs(point)>[148.5,105.]) or np.any(px<0) or np.any(px>[639.,359.]):
                return empty
            return dict(label=px.tolist(),label_source='grid',grid_inv=np.linalg.inv(h@self.basis).tolist())
        except (ValueError,np.linalg.LinAlgError):
            return empty



def _value(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError,ValueError):
        return None


def _point(x):
    a = np.asarray(x,float)
    return a if a.shape==(2,) and np.isfinite(a).all() else None


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _p95(values):
    return float(np.percentile(values,95)) if len(values) else None


def _length(row,arm,xy,label):
    field = row.get('length_error')
    if isinstance(field,dict):
        field = field.get(arm)
    elif arm!='D':
        field = None
    exact = _value(field)
    if exact is not None and exact>=0:
        return exact
    if row.get('grid_inv') is not None and row.get('label_source') in ('grid','sim'):
        try:
            inv = np.asarray(row['grid_inv'],float)
            if inv.shape==(3,3) and np.isfinite(inv).all() and np.linalg.matrix_rank(inv)==3:
                return float(np.linalg.norm(_project(inv,xy)-_project(inv,label)))
        except ValueError:
            pass
    return None


def _events(rows):
    """Save scalar errors only. Never join across placement, source or frame gaps."""
    prev = None
    last_return = None
    for row in rows:
        frame = int(row['id'])
        t = float(row['t'])
        if not np.isfinite(t) or (prev and t<prev['t']):
            raise ValueError('Expected monotonic capture timestamps')
        placed = bool(row['placed'])
        epoch = int(row['epoch'])
        mode = str(row['mode'])
        same = bool(prev and placed and prev['placed'] and prev['epoch']==epoch and prev['mode']==mode)
        adjacent = same and frame==prev['id']+1
        source = row.get('label_source')
        label = _point(row.get('label')) if source in ('grid','sim','manual') else None
        motion = _point(row.get('motion'))
        if placed and motion is None:
            raise ValueError(f'Missing placed motion at frame {frame}')
        dist = float(np.linalg.norm(motion)) if placed else 0.
        active = same
        moving = same and np.linalg.norm(motion-prev['motion'])>EPS
        returned = adjacent and dist<=EPS and prev['distance']>EPS
        # A person generally marks the desk after the pet has stopped. Keep that
        # observation distinct from a label on the exact frame of arrival.
        delay = None
        if not adjacent or t-prev['t']>.2:
            last_return = None
        elif returned:
            last_return = t
        elif moving or dist>EPS or (last_return is not None and t-last_return>10.):
            last_return = None
        elif last_return is not None and source=='manual' and label is not None:
            delay = t-last_return
            last_return = None
        size = _value(row.get('size'))
        # Legacy recordings attempted to display every frame. An explicit skip
        # still counts for tracking quality but cannot supply a renderer sample.
        submitted = bool(row.get('submitted',True))
        rx = _value(row.get('rx')) if submitted else None
        fps = _value(row.get('fps')) if submitted else None
        quality = str(row.get('quality'))
        delta = frame-prev['id'] if prev else 1
        r = dict(id=frame,epoch=epoch,mode=mode,placed=placed,active=active,t=t,source=source,
                 submitted=submitted,post_return_delay=delay,
                 adjacent=adjacent,visible=bool(row.get('visible')),quality=quality,limit=_value(row.get('limit')),
                 phase=('returns' if returned else 'moving' if moving else 'hold' if dist>EPS else 'stationary'),
                 motion=motion,distance=dist,labelled=label is not None,errors={},vectors={},
                 gap=max(delta-1,0),out_of_order=delta<=0,fps=fps if fps and fps>0 else None,
                 latency=(rx-t)*1000 if rx is not None and rx>=t else None)
        for a in ARMS:
            xy = _point(row.get(a))
            if not placed or label is None or xy is None:
                continue
            residual = xy-label
            px = float(np.linalg.norm(residual))
            step = None
            if adjacent and source==prev['source'] and a in prev['vectors']:
                step = float(np.linalg.norm(residual-prev['vectors'][a]))
            r['vectors'][a] = residual
            r['errors'][a] = dict(px=px,step=step,exact=_length(row,a,xy,label),
                                  approx=px/size if size and size>0 else None)
        yield r
        prev = r


def _metrics(samples,arm):
    e = [r['errors'][arm] for r in samples if arm in r['errors']]
    px = [x['px'] for x in e]
    step = [x['step'] for x in e if x['step'] is not None]
    exact = [x['exact'] for x in e if x['exact'] is not None]
    approx = [x['approx'] for x in e if x['approx'] is not None]
    return dict(n=len(e),mean=_mean(px),p95=_p95(px),steps=len(step),step_px=_mean(step),
                step_p95=_p95(step),jumps=sum(x>20. for x in step),
                n_l=len(exact),mean_l=_mean(exact),half_l=_mean([x<=.5 for x in exact]),
                n_l_approx=len(approx),mean_l_approx=_mean(approx),half_l_approx=_mean([x<=.5 for x in approx]))


def _span(rows):
    return rows[-1]['t']-rows[0]['t'] if len(rows)>1 else 0.


def _group(samples):
    result = dict(frames=len(samples),labelled=sum(r['labelled'] for r in samples),
                  coverage=_mean([r['labelled'] for r in samples]),
                  visible=_mean([r['visible'] for r in samples]),
                  availability=_mean([r['visible'] and r['quality'] in ('good','fair') for r in samples]),
                  quality=dict(Counter(r['quality'] for r in samples)),
                  sources=dict(Counter(r['source'] for r in samples if r['labelled'])),
                  peak_l=max((r['distance'] for r in samples),default=0.))
    result.update({a:_metrics(samples,a) for a in ARMS})
    return result


def _walking(r,limit):
    return (r['active'] and r['phase']=='moving' and r['limit']==limit
            and EPS<r['distance']<=limit+EPS)


def _summary(rows):
    active = [r for r in rows if r['active']]
    result = _group(active)
    submitted = sum(r['submitted'] for r in rows)
    times = [r['latency'] for r in rows if r['latency'] is not None]
    fps = [r['fps'] for r in rows if r['fps'] is not None]
    elapsed = _span(rows)
    result.update(received=len(rows),placed=sum(r['placed'] for r in rows),seconds=elapsed,
                  id_gaps=sum(r['gap'] for r in rows),out_of_order=sum(r['out_of_order'] for r in rows),
                  submitted=submitted,skipped=len(rows)-submitted,
                  submission_rate=submitted/len(rows) if rows else None,
                  ack_missing=submitted-len(times),ack_count=len(times),
                  latency_p95_ms=_p95(times),latency_mean_ms=_mean(times),
                  godot_fps=_mean(fps),godot_n=len(fps),
                  processing_fps=(len(rows)-1)/elapsed if elapsed>0 else None)
    stages = {k:_group([r for r in active if r['phase']==k])
              for k in ('stationary','moving','hold','returns')}
    checks = [r for r in active if r['post_return_delay'] is not None]
    stages['post_return'] = _group(checks)
    stages['post_return']['mean_delay_s'] = _mean([r['post_return_delay'] for r in checks])
    for limit in (6,8):
        stages['r'+str(limit)] = _group([r for r in active if _walking(r,limit)])
    result['stages'] = stages
    return result



def _jump_window(rows):
    """Two jumps refute the limit immediately. Passing needs a complete window."""
    from collections import deque
    run = None
    hits = deque()
    worst = 0
    complete = False
    for r in rows:
        labelled = r['source']=='grid' and 'D' in r['errors']
        step = r['errors'].get('D',{}).get('step')
        if not labelled or step is None or run is None or r['t']-run[1]>.2:
            hits.clear()
            run = (r['t'],r['t']) if labelled else None
            continue
        start,_ = run
        while hits and hits[0]<=r['t']-120:
            hits.popleft()
        if step>20:
            hits.append(r['t'])
        worst = max(worst,len(hits))
        complete |= r['t']-start>=120.
        run = start,r['t']
    return worst if complete or worst>1 else None


def _gates(rows,summary,completed,mismatches):
    live = bool(rows) and all(r['mode']=='live' for r in rows)
    active = [r for r in rows if r['active']]
    gates = {}

    def check(key,value,op,threshold,evidence,reason):
        enough = live and value is not None and bool(evidence)
        ok = enough and (value<=threshold if op=='<=' else value>=threshold)
        status = ('pass' if ok else 'fail') if enough else 'insufficient'
        gates[key] = dict(value=value,op=op,threshold=threshold,status=status,
                          reason=None if enough else reason if live else 'Requires a live camera session')

    def independent(r):
        return r['source'] in ('manual','grid') and 'D' in r['errors']

    static = [r for r in active if r['phase']=='stationary' and independent(r)]
    check('stationary',_metrics(static,'D')['mean'],'<=',8.,len(static)>=3 and _span(static)>=2.,
          'Need at least three live stationary labels spanning two seconds')
    back = [r for r in active if r['phase']=='returns' and independent(r)]
    check('returns',_metrics(back,'D')['mean'],'<=',8.,back,'Need a labelled return from a nonzero offset')
    for limit in (6,8):
        name = f'r{limit}'
        walk = [r for r in active if _walking(r,limit)]
        labels = [r for r in walk if r['source']=='grid' and independent(r)]
        ready = (len(labels)>=30 and len(labels)>=.95*len(walk)
                 and max((r['distance'] for r in labels),default=0.)>=limit-.01
                 and sum(r['errors']['D']['step'] is not None for r in labels)>=.90*len(walk))
        stats = _metrics(labels,'D')
        reason = f'Need a live {limit} L excursion with consecutive grid labels, >=30 samples and >=95% coverage'
        check(name+'_mean',stats['mean'],'<=',10. if limit==6 else 13.,ready,reason)
        if limit==6:
            check('r6_p95',stats['p95'],'<=',25.,ready,reason)
            check('r6_half_l',stats['half_l'],'>=',.8,ready and stats['n_l']==len(labels),
                  reason+' and an independent desk scale')
    check('jumps',_jump_window(rows),'<=',1,True,'Need 120 continuous seconds of independent grid labels')
    steady = summary['seconds']>=2. and summary['out_of_order']==0
    check('availability',summary['availability'],'>=',.95,_span(active)>=2.,
          'Need at least two seconds after placement')
    check('capture_processing_fps',summary['processing_fps'],'>=',14.,steady,
          'Need a capture and processing stream lasting at least two seconds')
    check('godot_fps',summary['godot_fps'],'>=',45.,steady and summary['godot_n']>=20,
          'Need at least 20 renderer FPS reports over an active stream')
    complete = (steady and summary['ack_count']>=20 and summary['ack_missing']==0
                and summary['submission_rate']>=.95)
    reason = 'Need at least 95% submission coverage and ACKs for every submission (at least 20)'
    check('latency',summary['latency_p95_ms'],'<=',120.,complete,reason)
    # A known mismatch refutes the zero-error requirement even on a partial log.
    check('mismatches',mismatches,'<=',0,mismatches is not None and (mismatches>0 or complete),
          reason+' with verified frame IDs')
    check('stability',summary['seconds'],'>=',900.,
          completed is True and steady and summary['seconds']>=900.,
          'Need explicit normal completion of at least 15 minutes of live operation')
    return gates


def evaluate(rows, *, completed=None, mismatches=None):
    """Summarize numeric frame records. Only independently labelled live evidence can pass.

    The supplied frame ID counts processed captures. Its gaps do not measure driver
    drops. RX records receipt of the submission ACK. Omitted submission flags are
    treated as submitted for old logs.
    Pass completed=True only on a clean shutdown, and mismatches only after checking
    the returned frame IDs. No unlabelled frame is counted as a correct prediction.
    """
    entries = list(_events(rows))
    grouped = defaultdict(list)
    for r in entries:
        if r['placed']:
            grouped[str(r['epoch'])].append(r)
    overall = _summary(entries)
    epochs = {k:_summary(v) for k,v in grouped.items()}
    gates = _gates(entries,overall,completed,mismatches)
    statuses = {v['status'] for v in gates.values()}
    status = 'fail' if 'fail' in statuses else 'insufficient' if 'insufficient' in statuses else 'pass'
    return dict(status=status,overall=overall,epochs=epochs,gates=gates,
                modes=dict(Counter(r['mode'] for r in entries)))


def spatial_scores(rows):
    """Descriptive observations after the operator's click. No physical truth is inferred."""
    active = [r for r in rows if r.get('placed')]
    calls = [r for r in active if r.get('geo_ms') is not None]
    updates = [r for r in calls if r.get('updated')]
    dt = _span(active)
    by_phase = {}
    for phase in dict.fromkeys(r.get('phase') for r in active):
        if not phase:
            continue
        part = [r for r in active if r.get('phase')==phase]
        obs = [r for r in part if 'zone_occupied' in r]
        by_phase[phase] = dict(frames=len(part),samples=len(obs),
            zone_clear=_mean([r['zone_clear'] for r in obs]),
            zone_occupied=_mean([r['zone_occupied'] for r in obs]),
            zone_observed=_mean([r['zone_seen'] for r in obs]),
            contact_frames=sum(bool(r.get('contact')) for r in part),
            ready=_mean([r['spatial']['ready'] for r in part]),
            max_distance=max(r['distance'] for r in part))
        stable = [r for r in obs if r['t']>=part[-1]['t']-4.]
        by_phase[phase]['last_four_seconds'] = dict(samples=len(stable),
            **{key:_mean([r[key] for r in stable if key in r])
               for key in ('zone_occupied','zone_clear','zone_seen','passage_clear','edge_path_clear')})
    return dict(observations=len(calls),accepted=len(updates),
                effective_hz=len(updates)/dt if dt else None,
                inference_ms_mean=_mean([r['geo_ms'] for r in calls]),
                inference_ms_p95=_p95([r['geo_ms'] for r in calls]),
                observation_age_p95_ms=_p95([r['spatial']['age']*1000 for r in active
                                             if r['spatial']['age']>=0]),
                motion_ready=_mean([r['spatial']['ready'] for r in active]),
                reasons=dict(Counter(r['reason'] for r in active if r.get('reason'))),
                travelled_l=sum(float(np.linalg.norm(r['executed'])) for r in active if 'executed' in r),
                blocked_frames=sum(bool(r.get('contact')) for r in active),prompts=by_phase)


if __name__=='__main__':
    print(write_board())
