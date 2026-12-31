"""A post-lock short test on new 007-H layouts. Keep features and labels, discard raw RGB."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import time

import cv2
import numpy as np
import tracks_h as paths

START = 899000
COUNT = 128
OUT = paths.ROOT / 'projection_k' / 'holdout'


def generator():
    spec = importlib.util.spec_from_file_location('_k_heldout',Path(__file__).with_name('scene_h.py'))
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    if max(sim.SEEDS[s]+sim.COUNTS[s] for s in sim.SEEDS)>START or START < 898128:
        raise ValueError('Overlap with H or J')
    sim.SEEDS['holdout'] = START
    sim.COUNTS['holdout'] = COUNT
    return sim


def render(sim, renderer, resources, seed):
    m,d,template = resources
    surface, obstacle = sim.layout(m,d,template,seed)
    data = sim.paths(m,d,seed)
    sim.mj.mjr_uploadTexture(m, renderer._mjr_context, 0)
    effects = sim.g.sensor_effects(sim.layout_seed(seed))
    steps = len(data['actions'])
    rgb = np.empty((steps+1,360,640,3),np.uint8)
    for t, image in enumerate(rgb):
        d.mocap_pos[0] = data['mocap'][t]
        sim.g.pose_camera(m,d,data['eye'][t],data['axes'][t])
        renderer.update_scene(d,camera='eye')
        renderer.render(out=image)
        sim.g.apply_sensor(image,effects,t,steps)
    data.update(surface=surface,obstacle=obstacle,fps=15,rgb_hash=hashlib.sha256(rgb).hexdigest())
    return rgb,data


def extract():
    import encode_h
    sim = generator()
    resources = sim.g.sim.renderer()
    started = time.perf_counter()
    encoder = encode_h.Encoder('cuda')
    with sim.mj.Renderer(resources[0],360,640) as renderer:
        for i in range(COUNT):
            file = paths.path(OUT/'observations',i)
            if file.exists():
                continue
            rgb,data = render(sim,renderer,resources,START+i)
            tracks = paths.extract(rgb)
            feat = np.concatenate([encoder.encode(rgb[t:t+96]) for t in range(0,len(rgb),96)])
            paths.save(file,**data,desc=feat[:,:198],grid=feat[:,198:].astype('e'),**tracks)
            del rgb
            if i%8 == 0 or i+1 == COUNT:
                print(i+1,round(time.perf_counter()-started,1),'seconds')


def evaluate():
    import data_h, infer_k, score_j, score_k, train_h, train_k
    models = {a:train_k.restore(OUT.parent/'seed_70801',a,'cuda') for a in 'ABCD'}
    unique = {}
    rows = []
    results = {a:[] for a in models}
    for first in range(0,COUNT,16):
        obs = []
        for i in range(first,first+16):
            with np.load(paths.path(OUT/'observations',i)) as f:
                if int(f['seed']) != START+i:
                    raise ValueError(i)
                obs.append(data_h.assemble(f['desc'],f['grid'],f['tracks'],f['info'],f['short'],
                                           f['long'],f['xy'][0],f['actions']))
                row = score_j.labels('holdout',i,f)
                if unique.setdefault(str(f['rgb_hash']),row['cluster'])!=row['cluster']:
                    raise ValueError('Duplicated observations across unrelated clusters')
                rows.append(row)
        for i,p in enumerate(infer_k.predict(models,obs),first):
            paths.save(paths.path(OUT/'pred',i),**p)
            for arm in models:
                results[arm].append(score_k.prediction(rows[i],p,arm))
    if len(unique)!=120 or len(set(unique.values()))!=120:
        raise ValueError('Unexpected shared camera streams')
    stats,contrasts = score_k.compare(rows,results)
    train_h.json_write(OUT/'scores.json',dict(start=START,count=COUNT,unique=len(unique),
                                              stats=stats,contrasts=contrasts))
    print({a:r['mean'] for a,r in stats.items()})


if __name__ == '__main__':
    import vision_g
    args = argparse.ArgumentParser()
    args.add_argument('--score-only',action='store_true')
    vision_g.prepare()
    if not args.parse_args().score_only:
        extract()
    evaluate()
