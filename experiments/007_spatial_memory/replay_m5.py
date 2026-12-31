"""Frozen 007-M5 replay. Isolate oracle variants from the RGB path."""
import argparse
import numpy as np

if __package__:
    from . import base_m, prepare_j, scale_i as geo, tracks_h as paths, view_m5 as model
else:
    import base_m, prepare_j, scale_i as geo, tracks_h as paths, view_m5 as model


def controls(h,world,travel,m,scale,pred):
    """Scorer-only substitutions. Do not feed any result back to estimate()."""
    labels = geo.labels(h,world,False)
    unit = labels['length_m']
    anchor = geo.project(h[1:],world[0])
    q = geo.project(np.linalg.inv(h[1:]),pred['A_origin'])
    e = geo.project(h[1:],q+unit*travel)
    native = geo.project(h[1:],q+.01*scale*travel)
    known,ok = model.project_at(m,anchor,travel,pred['B'])
    both = geo.project(h[1:],world[0]+unit*travel)
    np.testing.assert_allclose(both,labels['virtual'][1:],rtol=0,atol=.005)
    return dict(E=e,H=known,H_ok=ok,true_origin=anchor,exact=both,E_native=native)


def replay(split,i):
    def read(folder):
        return np.load(paths.path(folder/split,i))
    with read(base_m.OUT/'base') as old, read(model.OUT/'maps') as maps, read(model.OUT/'refs') as refs:
        seed = int(old['seed'])
        if seed!=int(maps['seed']) or seed!=int(refs['seed']):
            raise ValueError('Mismatched input seeds')
        raw,first,chart = [old[k].astype(float) for k in ('M0','first','chart')]
        click = raw[0]
        m,travel = maps['m'][1:],maps['travel']
        pred = model.estimate(raw[1:],click,chart,first[1:],travel,m,old['support'],
                              refs['single'],refs['single_ok'],refs['multi'],refs['multi_ok'])
        pred.update(M0_size=old['M0_size'],ref_support=refs['support'])
        np.testing.assert_allclose(model.transform(chart,first[1:]),raw[1:],atol=.005,rtol=0)
        # Truth is opened only after every candidate has emitted its complete stream.
        with np.load(prepare_j.source(split,i)) as z:
            if int(z['seed'])!=seed:
                raise ValueError('Incorrect source')
            pred.update(controls(z['H'],z['world'],travel,m,float(maps['scale']),pred))
            np.testing.assert_allclose(pred['true_origin'],z['anchor'][1:],atol=.0001,rtol=0)
        for key in 'ABCDEFGH':
            pred[key] = np.vstack([click,pred[key]])
            if pred[key].shape!=raw.shape or not np.isfinite(pred[key]).all():
                raise ValueError(f'Invalid {key} in {split} {i}')
        paths.save(paths.path(model.OUT/'pred'/split,i),seed=seed,**pred)
        return np.array([len(travel),*(int(pred[k].sum()) for k in
                            ('B_ok','D_accept','F_accept','G_accept','H_ok'))])


def run(splits):
    for split in splits:
        totals = sum(replay(split,i) for i in range(prepare_j.COUNTS[split]))
        print(split,'steps / valid B,D,F,G,H',totals,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits',nargs='+',choices=model.SPLITS,default=model.SPLITS)
    run(p.parse_args().splits)
