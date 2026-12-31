"""Paired legacy and perspective reprojection scores. No renderer labels in estimates."""
import json
from pathlib import Path
import numpy as np
from runtime.perspective import DeskCamera


OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/live_o6'
# Virtual calibration points in body lengths, facing the initial camera.
MARKS = np.array([[0,0,0],[0,0,1.],[.25,.33,0.],[-.25,.33,0.],
                  [.25,-.33,0.],[-.25,-.33,0.],[0,-.35,.7],[0,.6,.4]])


def truth_points(truth):
    xyz = (MARKS-truth['eye_l'])@np.asarray(truth['cv']).T
    q = xyz@np.asarray(truth['K']).T
    return q[:,:2]/q[:,2:],xyz[0,2]


def projected(pose):
    # Read back the same basis, lens and body transform sent to Godot.
    vertices = 2.*MARKS[:,[0,2,1]]*[1.,1.,-1.] + pose['foot']
    axes = np.column_stack([pose[k] for k in ('right','up','back')])
    local = (vertices-pose['eye'])@axes
    focal = 180./np.tan(np.deg2rad(pose['fov'])/2.)
    return [319.5,179.5]+local[:,:2]*[focal,-focal]/-local[:,2:]


def errors(estimate,truth):
    v = estimate-truth
    return np.linalg.norm(v[1:]-v[0],axis=1).tolist()


def stats(values):
    x = np.asarray(values).ravel()
    if not len(x):
        return None
    return dict(n=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),
                mean=float(x.mean()),maximum=float(x.max()))


def aggregate(rows):
    paired = [r for r in rows if 'new_px' in r]
    def collect(key):
        return stats([r[key] for r in paired])
    return dict(frames=len(rows),paired=len(paired),
                coverage=len(paired)/max(1,len(rows)),
                foot_px=stats([r['foot_px'] for r in rows]),
                old_area_error_pct=stats([r['area_pct'] for r in rows]),
                **{k:collect(k) for k in ('old_px','new_px','pitch_deg','orbit_deg','scale_pct',
                                         'zoom_pct','pin_px')})


def score(records):
    camera = DeskCamera()
    result = []
    # Orthographic projection in pet.gd, fixed elevation, front toward -desk Y.
    classic = MARKS@np.array([[1.,0.],[0.,-np.sin(.34)],[0.,-np.cos(.34)]])
    for i,r in enumerate(records):
        # Simulate a fixed two-frame inference lag at 15 Hz, measured live delay is separate.
        if i>=2:
            source = records[i-2]
            if source.get('plane'):
                camera.observe((i-2)/15,source['H'],source['K'],source['plane'])
        prediction = camera.project(i/15,r['H'],[0.,0.],r['D'],r['size'],r['grade'])
        truth = r['truth']
        points,z = truth_points(truth)
        h = np.array(truth['H'])
        area = np.sqrt(abs(np.linalg.det(h)/h[2,2]**3))
        if not i:
            z0,old0 = z,r['size']
        row = dict(i=i,phase=r['phase'],truth_zoom=z0/z,legacy_zoom=r['size']/old0,
                   foot_px=float(np.linalg.norm(points[0]-r['D'])),area_pct=100.*abs(r['size']/area-1.))
        if prediction:
            pose,metrics = prediction
            new = projected(pose)
            cv = np.array(truth['cv'])
            pitch = np.rad2deg(np.arcsin(-cv[2,2]))
            orbit = np.rad2deg(np.arctan2(cv[0,1],cv[0,0]))
            row.update(old_px=errors(classic*r['size']+r['D'],points),
                       new_px=errors(new,points),pin_px=float(np.linalg.norm(new[0]-r['D'])),
                       pitch_deg=abs(metrics['pitch']-pitch),orbit_deg=abs(metrics['orbit']-orbit),
                       scale_pct=100.*abs(metrics['pixels_per_l']*z/truth['K'][0][0]-1.),
                       zoom_pct=100.*abs(metrics['zoom']*z/z0-1.),**metrics)
        result.append(row)
    return result


def main():
    records = [json.loads((OUT/'observations'/f'{i}.json').read_text()) for i in range(8)]
    assert all(len(rr)==180 for rr in records)
    scenes = [score(rr) for rr in records]
    rows = sum(scenes,[])
    report = dict(overall=aggregate(rows),passes=[aggregate(s) for s in scenes],
                  phases={phase:aggregate([r for r in rows if r['phase']==phase])
                          for phase in dict.fromkeys(r['phase'] for r in rows)},
                  tracking_only=aggregate([r for r in rows if r.get('tracking_only')]),
                  keyframes=[{k:{key:float(v) for key,v in s[i].items()
                                if key in ('truth_zoom','legacy_zoom','zoom','pitch','orbit','foot_px')}
                              for k,i in [('near',38),('high',86),('low',116),('side',150),('return',179)]}
                             for s in scenes])
    (OUT/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(report['overall'],indent=2))
    print('Tracked without recent plane:',report['tracking_only']['paired'])


if __name__=='__main__':
    main()
