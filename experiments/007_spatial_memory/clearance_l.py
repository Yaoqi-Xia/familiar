"""Validate virtual targets on the J follow-up scenes with the existing I checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import clearance_i, prepare_j
else:
    import clearance_i, prepare_j


OUT = prepare_j.tracks_h.ROOT/'perspective_l'/'clearance'/'fresh'


def fresh_scene():
    # Same private schedule as prepare_j.generate. Leave scene_h unmodified.
    name = (__package__ + '.' if __package__ else '') + '_l_scene'
    spec = importlib.util.spec_from_file_location(name,Path(__file__).with_name('scene_h.py'))
    scene = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scene)
    scene.SEEDS['fresh'] = prepare_j.FRESH_SEED
    scene.COUNTS['fresh'] = prepare_j.COUNTS['fresh']
    return scene


def audit():
    scene = fresh_scene()
    m,d,template = scene.g.sim.renderer()
    OUT.mkdir(parents=True,exist_ok=True)
    report = {}
    for i in range(scene.COUNTS['fresh']):
        seed = prepare_j.FRESH_SEED+i
        layout = scene.layout(m,d,template,seed)
        with np.load(prepare_j.source('fresh',i)) as z:
            if seed!=int(z['seed']) or layout!=(str(z['surface']),str(z['obstacle'])):
                raise ValueError(f'J scene mismatch at {seed}')
            world, mocap = z['world'], z['mocap']
            camera = z['eye'],z['axes'],float(z['focal'])
            length = clearance_i.body_length(camera[0][0],camera[1][0],camera[2])
            result = dict(length=length)
            for name,pivot in (('virtual',0),('paired',-1)):
                if pivot and int(z['pair'])<0:
                    continue
                route = world[pivot]+(world-world[pivot])*(length/(2*float(z['radius_m'])))
                points, masks = clearance_i.check(m,d,route,length,camera,mocap)
                result[name] = points
                key = 'paired_safe' if pivot else 'safe'
                result[key] = clearance_i.record(report.setdefault(name,{}),masks)
        prepare_j.tracks_h.save(prepare_j.tracks_h.path(OUT,i),**result)
    (OUT/'checks.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    audit()
