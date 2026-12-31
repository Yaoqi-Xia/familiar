"""007-M4. Isolate historical location error with fixed replay evidence and search centers."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_m as score
else:
    import score_m as score


base = score.base
mean = score.mean
p95 = score.p95
ARMS = ('M0','B','O','C','OS','R','D')
WINDOW = 48.
PAD = 31.5
PRIMARY = ('all','both_valid','inside','exit','both_valid_inside','both_valid_exit',
           'both_valid_window','both_valid_outside_window')


def inside(points, pad=0.):
    return ((points>=pad)&(points<=[639.-pad,359.-pad])).all(-1)


def clip(row, pred, first):
    """Use identical ordinary paths for every arm. Never use adjusted paired clicks."""
    if int(pred['seed'])!=row['seed']:
        raise ValueError('Seed mismatch')
    n = row['n']
    xy = {a:np.asarray(pred[a],float) for a in ARMS}
    for a,v in xy.items():
        base.h.checks(v,row['virtual'],a)
    err = {a:base.geo.norm((p-row['virtual'])[1:]) for a,p in xy.items()}
    accept = {a:pred[a+'_accept'] for a in ARMS if a!='M0'}
    if any(mask.dtype!=np.bool_ or mask.shape!=(n,) for mask in accept.values()):
        raise ValueError('Invalid acceptance stream')
    ref = pred['D_ref']
    recent = pred['R_ref']
    time = np.arange(1,n+1)
    if (recent.shape!=(n,) or (recent<0).any() or (recent>=time).any()
            or not np.array_equal(ref,np.where(accept['C'],0,recent))):
        raise ValueError('Invalid D reference')
    np.testing.assert_array_equal(accept['D'],accept['C']|accept['R'])
    np.testing.assert_array_equal(xy['D'][1:],np.where(
        accept['C'][:,None],xy['C'][1:],xy['R'][1:]))
    center = xy['M0'][1:]
    history = np.asarray(pred['diag_historical_error'],float)
    np.testing.assert_allclose(history,base.geo.norm(first-row['static']),atol=1.e-5,rtol=1.e-7)
    if history.shape!=(n,) or not np.isfinite(history).all():
        raise ValueError('Incorrect historical offsets')
    tests = dict(center=inside(center),template_B=inside(first,PAD),
                 template_O=inside(row['static'],PAD),
                 window=np.max(np.abs(row['virtual'][1:]-center),axis=1)<=WINDOW,
                 target=row['target_in_frame'])
    for name,key in [('B','initial'),('O','oracle'),('R','near')]:
        evidence = pred['diag_'+key]
        if evidence.shape!=(n,7) or not np.isin(evidence[:,6],[0,1]).all():
            raise ValueError('Expected seven E3 evidence columns')
        valid = evidence[:,6]>0
        tests['valid_'+name] = valid
        if name!='R':
            np.testing.assert_array_equal(valid,tests['center']&tests['template_'+name])
        if (accept[name]&~valid).any():
            raise ValueError('An accepted read lacks a valid template')
    for a,b in [('C','B'),('OS','O')]:
        if (accept[a]&~tests['valid_'+b]).any():
            raise ValueError('Invalid strict acceptance')
    both = tests['valid_B']&tests['valid_O']
    tests.update(both_valid=both, both_accept=accept['B']&accept['O'],
                 strict_both_accept=accept['C']&accept['OS'])
    near = accept['D']&(ref>0)
    first_read = accept['D']&(ref==0)
    np.testing.assert_array_equal(first_read,accept['C'])
    subset = dict(all=np.ones(n,bool),inside=~row['exit'],exit=row['exit'],
                  both_valid_inside=both&~row['exit'],both_valid_exit=both&row['exit'],
                  outside_window=~tests['window'],both_valid_window=both&tests['window'],
                  both_valid_outside_window=both&~tests['window'],
                  both_valid_target_in_frame=both&tests['target'],
                  both_valid_target_offscreen=both&~tests['target'],
                  both_valid_history_le8=both&(history<=8.),
                  both_valid_history_gt8=both&(history>8.),
                  B_only=tests['valid_B']&~tests['valid_O'],
                  O_only=tests['valid_O']&~tests['valid_B'])
    for k in ('both_valid','window','both_accept','strict_both_accept'):
        subset[k] = tests[k]
    return dict(cluster=row['cluster'],errors=err,accept=accept,tests=tests,history=history,
                first=first_read,near=near,near_queries=(~accept['C'])&(recent>0),
                age=time-ref,**subset)


def outcomes(err, ref, age):
    change = err-ref
    return dict(n=len(change),mean=mean(err),m0=mean(ref),delta=mean(change),
                improved_n=int((change<0).sum()),worsened_n=int((change>0).sum()),
                unchanged_n=int((change==0).sum()),age_steps=mean(age))


def section(rows, mask):
    keep = np.concatenate([r[mask] for r in rows])
    def pool(key, field=None):
        values = [r[key] if field is None else r[key][field] for r in rows]
        return np.concatenate(values)[keep]

    history = pool('history')
    counts = {k:int(pool('tests',k).sum()) for k in rows[0]['tests']}
    n = len(history)
    result = dict(n=n,counts=counts,rates={k:v/n if n else None for k,v in counts.items()},
                  history=dict(mean=mean(history),p95=p95(history)),
                  errors={},contrasts={})
    errors = {k:pool('errors',k) for k in ARMS}
    for name, px in errors.items():
        item = dict(mean=mean(px),p95=p95(px))
        if name!='M0':
            accepted = pool('accept',name)
            item.update(accept_n=int(accepted.sum()),accept=mean(accepted))
        result['errors'][name] = item
    for a,b in [('O','B'),('OS','C')]:
        if mask in PRIMARY:
            value = base.h.paired(rows,[r['errors'][a] for r in rows],
                                  [r['errors'][b] for r in rows],mask)
        else:
            # Acceptance-conditioned comparisons are descriptive only.
            value = dict(delta=mean(errors[a]-errors[b])) if n else None
        result['contrasts'][a+'-'+b] = value
    result['D'] = dict(near_queries=int(pool('near_queries').sum()))
    for source in ('first','near'):
        hit = pool(source)
        result['D'][source] = outcomes(errors['D'][hit],errors['M0'][hit],pool('age')[hit])
    return result


def summarize(rows):
    keys = PRIMARY + ('window','outside_window','both_accept','strict_both_accept',
                      'both_valid_target_in_frame','both_valid_target_offscreen',
                      'both_valid_history_le8','both_valid_history_gt8','B_only','O_only')
    result = {k:section(rows,k) for k in keys}
    result.update(clips=len(rows),clusters=len({r['cluster'] for r in rows}))
    return result


def run(folder, splits):
    result = dict(splits=splits,seed=base.h.SEED,resamples=base.h.RESAMPLES,window_px=WINDOW,
                  template_margin_px=PAD,offline_only=['O','OS'],ci_sections=PRIMARY)
    for split in splits:
        rows = []
        for i in range(base.COUNTS[split]):
            file = base.paths.path(folder/'pred'/split,i)
            try:
                row = base.scene(split,i)
                with np.load(file) as pred, np.load(base.paths.path(folder/'base'/split,i)) as raw:
                    if int(raw['seed'])!=row['seed']:
                        raise ValueError('Wrong baseline')
                    rows.append(clip(row,pred,raw['first'][1:]))
            except Exception as exc:
                raise ValueError(f'Cannot diagnose {file}') from exc
        result[split] = report = summarize(rows)
        print(split,'both valid',report['both_valid']['n'],'of',report['all']['n'],
              'paired changes',report['both_valid']['contrasts'],flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=score.OUT)
    parser.add_argument('--splits',nargs='+',choices=tuple(base.COUNTS),default=tuple(base.COUNTS))
    parser.add_argument('--output',type=Path,default=score.OUT/'diagnostics.json')
    args = parser.parse_args()
    report = run(args.folder,args.splits)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.output.with_suffix('.part.json')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(args.output)
