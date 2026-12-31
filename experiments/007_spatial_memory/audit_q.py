"""CPU-only 007-Q audit of cached sensor features against held-out simulator truth.

The scorer reads H_true only after packing. It never generates a feature,
updates a model or opens a camera. Run as a module from the project root.
"""
import json
from pathlib import Path

import cv2
import numpy as np


BASE = Path(__file__).resolve().parents[2] / 'runs/007_spatial_memory'
SOURCE = BASE / 'world_p/data'
CACHE = BASE / 'world_q/features'
REPORT = BASE / 'world_q/registration.json'
ACTIVE = slice(28,100)
V,U = np.mgrid[2:360:5,2:640:5].astype(float)
PIXELS = np.stack([U,V,np.ones_like(U)],axis=-1)


def statistics(values):
    if not len(values):
        return None
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),
                p95=float(np.percentile(values,95)))


def project(xy,h):
    xyw = xy @ h[:,:2].T + h[:,2]
    return xyw[...,:2]/xyw[...,2:],xyw[...,2]>0


def desk(xy,bounds):
    left,right,near,far = bounds
    x,y = xy[...,0],xy[...,1]
    return (x>left+.2)&(x<right-.2)&(y>near+.2)&(y<far-.2)


def verify(rgb,features):
    """Independently verify all RGB samples and every geometry validity bit."""
    expected = np.stack([cv2.resize(im,(128,72),interpolation=cv2.INTER_AREA)
                         for im in rgb]).astype('f')/127.5-1.
    area = features[:,ACTIVE]
    valid = area[...,9]>0
    if not (np.array_equal(expected.astype('e'),area[...,:3]) and
            np.array_equal(valid,area[...,9]) and not area[...,3:9][~valid].any() and
            not features[:,:28].any() and not features[:,100:].any() and
            np.isfinite(features).all()):
        raise ValueError('Invalid feature channel or first-person registration')
    length = np.linalg.norm(area[...,6:9].astype('f')[valid],axis=-1)
    if np.abs(length-1.).max(initial=0)>.002:
        raise ValueError('Non-unit normals')
    return valid.sum(axis=(1,2))


def pixel_rows(frame,H,H_true,bounds):
    """Compare cached xyz to the ray's true intersection with a visible desk."""
    xy,front = project(PIXELS[...,:2],np.linalg.inv(H_true))
    chart,_ = project(PIXELS[...,:2],np.linalg.inv(H))
    fields = [np.linalg.norm(xy,axis=-1),frame[...,9],
              np.linalg.norm(frame[...,3:5]-xy,axis=-1),np.abs(frame[...,5]),
              np.linalg.norm(chart-xy,axis=-1),
              np.rad2deg(np.arccos(np.clip(frame[...,8],-1.,1.)))]
    return np.stack(fields,axis=-1)[front & desk(xy,bounds)]


def pixel_metrics(rows):
    output = {}
    for lo,hi in [(0,1),(0,4),(4,8),(8,50)]:
        selected = rows[(rows[:,0]>=lo)&(rows[:,0]<hi)]
        valid = selected[selected[:,1]>0]
        output[f'{lo}_to_{hi}_L'] = dict(
            pixels=len(selected),valid=len(valid),xy_L=statistics(valid[:,2]),
            abs_height_L=statistics(valid[:,3]),inverse_chart_xy_L=statistics(valid[:,4]),
            normal_deg=statistics(valid[:,5]))
    return output


def positions(poses):
    foot = poses[...,:2]
    angle = poses[...,2]
    forward = np.stack([-np.sin(angle),np.cos(angle)],axis=-1)
    return np.stack([foot,foot+forward],axis=-2)


def bounds_count(H,poses):
    uvw = np.einsum('tij,etkj->etki',H[:,:,:2],positions(poses))+H[None,:,None,:,2]
    uv = uvw[...,:2]/uvw[...,2:]
    x,y = uv[...,0],uv[...,1]
    inside = (x>=0)&(x<640)&(uvw[...,2]>0)
    ok = inside & (y>=0)&(y<360)
    padding = inside & (y>=-140)&(y<500)&~ok
    return np.stack([ok,padding,~(ok|padding)],axis=-1).sum(axis=(0,1))


def relative_rows(frame,H,H_true,bounds,poses):
    """Probe native XYZ at Q's projected logical foot and one-L forward point.

    Require both the requested position and all contributing pixels to lie on
    the desk with 0.2 L clearance. This avoids sampling the lower plane at edges.
    """
    query = positions(poses.reshape(-1,3).astype(float))
    uv,front = project(query,H)
    cell = (uv-2.)/5.
    ix = np.floor(cell).astype(int)
    d = cell-ix
    visible = front & desk(query,bounds)
    valid = visible.copy()
    xyz = np.zeros((*query.shape[:2],3))
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        px = ix+[dx,dy]
        xyw,above = project(px*5.+2.,np.linalg.inv(H_true))
        visible &= above & desk(xyw,bounds) & ((px>=0)&(px<[128,72])).all(-1)
        feat = frame[px[...,1].clip(0,71),px[...,0].clip(0,127)]
        valid &= feat[...,9]>0
        weight = np.where(np.array([dx,dy]),d,1.-d).prod(-1)
        xyz += feat[...,3:6]*weight[...,None]
    valid &= visible
    # Subtraction of the internal pose cancels on both sides of a direct
    # relative-position comparison. Report the bias at the two query centers
    # and the pairwise vector error with any shared offset removed.
    residual = xyz[...,:2]-query
    distance = np.linalg.norm(query[:,0],axis=1)
    pair = np.linalg.norm(residual[:,1]-residual[:,0],axis=1)
    return np.column_stack([distance,visible,valid,np.linalg.norm(residual,axis=-1),
                            abs(xyz[...,2]),pair])


def relative_metrics(rows):
    result = {}
    for key,select in [('all',rows),('under_4_L',rows[rows[:,0]<4]),('at_least_4_L',rows[rows[:,0]>=4])]:
        sample = dict(poses=len(select))
        for i,label in enumerate(('foot','one_L_ahead')):
            v = select[select[:,3+i]>0]
            sample[label] = dict(visible=int(select[:,1+i].sum()),valid=len(v),
                                 xy_L=statistics(v[:,5+i]),abs_height_L=statistics(v[:,7+i]))
        both = select[(select[:,3:5]>0).all(1)]
        sample['forward_vector'] = dict(valid=len(both),xy_L=statistics(both[:,9]))
        result[key] = sample
    return result


def audit():
    cv2.setNumThreads(1)
    splits,pixels,local = {},[],[]
    for split,count in [('train',1024),('val',128),('test',256)]:
        coverage = []
        view = np.zeros((2,3),dtype=np.int64)
        for i in range(count):
            filename = f'{i:04d}'
            x = np.load(CACHE/split/(filename+'.npy'),allow_pickle=False)
            with np.load(SOURCE/split/(filename+'.npz'),allow_pickle=False) as d:
                rgb,h,poses = d['rgb'],d['H'],d['pos'][:,1:]
                if x.dtype!=np.float16 or x.shape!=(len(rgb),128,128,10):
                    raise ValueError(f'Unexpected feature layout in {split}/{filename}')
                coverage.extend(verify(rgb,x))
                view += bounds_count(h[d['frame'][1:]],poses)
                if split=='test' and str(d['case']) in ('plane','edge'):
                    args = x[0,ACTIVE].astype(float),h[0],d['H_true'][0],d['bounds']
                    pixels.append(pixel_rows(*args))
                    local.append(relative_rows(*args,poses))
        n = len(coverage)*72*128
        valid = int(sum(coverage))
        probes = {key:dict(inside=int(v[0]),padding=int(v[1]),other=int(v[2]))
                  for key,v in zip(('foot','one_L_ahead'),view)}
        splits[split] = dict(scenes=count,frames=len(coverage),failed_frames=coverage.count(0),
                             active_pixels=n,invalid_pixels=n-valid,valid_fraction=valid/n,
                             rgb_mismatches=0,query_centers=probes)
        print(split,splits[split],flush=True)
    return dict(splits=splits,registration_scenes=len(pixels),
                protocol=[
                    'All 007-P source frames checked against Q RGB and validity, excluding padding.',
                    'Query centers use all original P next poses. Extras and action alternatives are excluded.',
                    'Geometric errors use test plane and edge scenes only, excluding 0.2 L near boundaries.',
                    'Pixels use grid centers at 5*i+2. Distance bins from chart origin overlap below 1 L.',
                    'Relative probes sample raw XY and height at estimated H by bilinear interpolation.',
                    'Per-probe XY is the error after subtracting logical pet XY from input and reference.',
                    'Forward vector subtracts sampled foot XY from sampled ahead XY to cancel shared offset.',
                    'No obstacle-surface accuracy, tracker drift or real-world pose claims.'],
                pixel_errors=pixel_metrics(np.concatenate(pixels)),
                relative_probes=relative_metrics(np.concatenate(local)))


if __name__=='__main__':
    results = audit()
    REPORT.write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
    print(REPORT,results['relative_probes']['all'])
