"""Check switch events, peak displacement and residual jumps without changing any predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import replay_m6 as run, smooth_m6, score_m6
else:
    import replay_m6 as run, smooth_m6, score_m6


OUT = run.OUT
norm = run.geo.norm


def oracle(split,ids):
    """Replace one mapping at a time on paired routes, only after scoring all causal paths."""
    errors = []
    for i in ids:
        with np.load(run.path(OUT/'pred'/split,i)) as pred, np.load(
                run.path(run.base_m.OUT/'base'/'long',i)) as old, np.load(
                run.path(run.OLD/'wide'/'long',i)) as ref:
            inv = pred['inv']
            truth = pred['target'][1:]
            local = old['chart'].astype(float)
            ideal = np.linalg.inv(inv[1:])@inv[0]
            # Use the same first-view point that fed A and D.
            first = run.geo.project(np.linalg.inv(local),pred['A'][1:])
            np.testing.assert_allclose(run.view_m5.transform(local,first),pred['A'][1:],atol=.001,rtol=0)
            registered = run.geo.project(ideal,first)
            # Exact virtual contact in the original view. No reference is refit.
            true_first = run.geo.project(np.linalg.inv(ideal),truth)
            source = run.view_m5.transform(local,true_first)
            corrected = smooth_m6.compare(true_first,source,local,ref['wide'],ref['wide_ok'])['D']
            np.testing.assert_allclose(run.geo.project(ideal,true_first),truth,atol=.0001,rtol=0)
            errors.append(np.stack([norm(registered-truth),norm(corrected-truth)],axis=1))
    aligned,projection = np.concatenate(errors).mean(0)
    return dict(true_alignment=float(aligned),true_first_with_D=float(projection))


def measure(file,camera):
    with np.load(file) as z:
        index = int(file.stem.split('_')[-1])
        row = score_m6.measure(z,index)
        if row is None:
            raise ValueError('Birth left the image')
        raw,chosen = z['A'],z['D']
        step = {a:row['step'][:,j] for j,a in enumerate(score_m6.ARMS)}
        jump = {a:step[a]>20 for a in step}
        accepted,confirmed = row['accept'],z['confirmed']
        previous = np.r_[False,accepted[:-1]]
        if (confirmed & ~(accepted&previous)).any():
            raise ValueError('An isolated match reached D')
        switch = accepted!=previous
        peak = abs(row['distance']-row['distance'].max())<1.e-6
        correction = norm(np.diff(chosen-raw,axis=0))
        if correction.max()>smooth_m6.MAX_UPDATE+1.e-7:
            raise ValueError('Correction cap exceeded')
        history = np.arange(len(step['D']))+1
        gaps = history - np.maximum.accumulate(history*confirmed)
        events = []
        if jump['D'].any():
            with np.load(run.path(run.base_m.OUT/'base'/camera,index)) as source:
                support = source['support']
            for t in np.flatnonzero(jump['D']):
                events.append(dict(i=index,t=int(t+1),distance=float(row['distance'][t]),
                          switch=bool(switch[t]),accepted=bool(accepted[t]),confirmed=bool(confirmed[t]),
                          inside=bool(row['inside'][t]),support=int(support[t]),
                          correction=float(correction[t]),**{a:float(step[a][t]) for a in 'AWD'}))
        avg = {a:row['px'][:,score_m6.ARMS.index(a)].mean() for a in 'AWD'}
        return dict(index=index,events=events,mean=avg,transitions=int(switch.sum()),
                    recovered=int((jump['W']&~jump['D']).sum()),
                    shared_with_a=int((jump['A']&jump['D']).sum()),confirmed=int(confirmed.sum()),
                    switched_w=int((switch&jump['W']).sum()),switched_d=int((switch&jump['D']).sum()),
                    new_vs_a=int((jump['D']&~jump['A']).sum()),max_gap=int(gaps.max()),
                    max_correction=float(correction.max()),max_l=float(row['distance'].max()),
                    samples=row['px'][peak,-1],units=row['units'][peak,-1])


def audit():
    scores = json.loads((OUT/'scores.json').read_text())
    timing = json.loads((OUT/'benchmark.json').read_text())
    if any(r['accept_mismatch'] or r['confirm_mismatch'] or r['max_px']>=.005 for r in timing['cases']):
        raise ValueError('Streaming replay mismatch')
    source = run.fingerprint()
    result = dict(splits=scores['splits'],code=source)
    if sorted(scores['paired']['ids'])!=sorted(scores['long']['ids']):
        raise ValueError('Cameras not paired across every route')
    for split in scores['splits']:
        info = json.loads((OUT/'audit'/(split+'.json')).read_text())
        if info['source']!=source or info['ids']!=scores[split]['ids']:
            raise ValueError('Replay version or coverage mismatch')
        camera = 'long' if split in run.ADDED else split
        rows = [measure(run.path(OUT/'pred'/split,i),camera) for i in info['ids']]
        e = np.concatenate([r['samples'] for r in rows])
        units = np.concatenate([r['units'] for r in rows])
        events = [item for r in rows for item in r['events']]
        out = {k:sum(r[k] for r in rows) for k in ('shared_with_a','new_vs_a','transitions',
                  'recovered','switched_w','switched_d','confirmed')}
        if len(events)!=scores[split]['main']['D']['jumps'] or out['confirmed']!=info['confirmed']:
            raise ValueError('Mismatch in jump count or confirmations')
        for arm in 'AW':
            out['better_than_'+arm] = sum(int(r['mean']['D']<r['mean'][arm]-1.e-6) for r in rows)
            out['worse_than_'+arm] = sum(int(r['mean']['D']>r['mean'][arm]+1.e-6) for r in rows)
        out.update(peak_steps=len(e),peak_mean=float(e.mean()),peak_p95=float(np.percentile(e,95)),
                   peak_mean_l=float(units.mean()),peak_half=float(np.mean(units<=.5)),
                   max_gap=max(r['max_gap'] for r in rows),
                   max_correction=max(r['max_correction'] for r in rows),events=events)
        if split in run.ADDED:
            out['offline_only'] = oracle(split,info['ids'])
        result[split] = out
        print(split,len(events),out['shared_with_a'],out['new_vs_a'],out['switched_d'],
              round(out['peak_mean'],2),flush=True)
    if len(result['long']['events']) or result['long']['recovered']!=103:
        raise ValueError('Original M5 long event regression')
    root = Path(__file__).parent
    result['sources'] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*_m6.py')
                         if not f.name.startswith('test_') and f.name!='independent_m6.py'}
    (OUT/'diagnostics.json').write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__=='__main__':
    audit()
