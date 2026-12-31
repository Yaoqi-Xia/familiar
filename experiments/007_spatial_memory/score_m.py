"""Score the frozen 007-M local matching replays against 007-L body-length goals."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import score_l as base
else:
    import score_l as base


OUT = base.paths.ROOT / 'local_m'
ARMS = ('M0','B','C','R','D','O')
JUMP_PX = 20.
REPLAY_TOL = .005
mean = base.mean
p95 = base.h.p95


def replay_error(pred, archived, paired):
    """The baseline is the archived raw geometry on regular and adjusted clicks."""
    out = {}
    for suffix in (('', '_paired') if paired else ('',)):
        a = pred['M0'+suffix]
        b = archived['P1_raw'+suffix]
        if a.shape != b.shape:
            raise ValueError('Incorrect M0 replay length')
        err = float(np.max(np.abs(a.astype(float)-b)))
        if not np.isfinite(err) or err >= REPLAY_TOL:
            raise ValueError(f'M0{suffix} differs from 007-L P1_raw{suffix} by {err} px')
        out['M0'+suffix] = err
    return out


def measure(row, pred, arm):
    # The raw-path reader accepts contact trajectories without a diameter or calibration.
    key = arm+'_raw'
    path = {key:pred[arm]}
    if row['cluster'] >= 0:
        path[key+'_paired'] = pred[arm+'_paired']
    item = base.measurement(row,path,key)
    accept = np.zeros(row['n'], bool) if arm=='M0' else pred[arm+'_accept']
    if accept.shape!=(row['n'],) or accept.dtype!=np.bool_:
        raise ValueError(f'Expected a Boolean post-click acceptance mask for {arm}')
    item.update(accept=accept,jump=(item['step']>JUMP_PX).astype(float))
    return item


def relative(value, reference):
    """Signed percent change against the baseline. Positive means higher error."""
    if value is None or not reference:
        return None
    return float(100*(value-reference)/reference)


def acceptance(px, ref, accept):
    # Accepted and rejected subsets can have different difficulty. Always compare
    # an accepted reading with M0 at that exact time on the same trajectory.
    d = px[accept]-ref[accept]
    return dict(accept_n=len(d),accept=mean(accept),accepted_mean=mean(px[accept]),
                accepted_m0=mean(ref[accept]),accepted_delta=mean(d),
                improved_n=int((d<0).sum()),worsened_n=int((d>0).sum()),
                tied_n=int((d==0).sum()),improved=mean(d<0),worsened=mean(d>0),
                rejected_mean=mean(px[~accept]),rejected_m0=mean(ref[~accept]))


def metrics(items, reference):
    """All-frame quality, motion continuity and accepted-match effectiveness."""
    px = np.concatenate([m['px'] for m in items])
    ref = np.concatenate([m['px'] for m in reference])
    step = np.concatenate([m['step'] for m in items])
    accept = np.concatenate([m['accept'] for m in items])
    jumps = step>JUMP_PX
    goals = [m['px'][-1] for m in items]
    delta = np.array([mean(m['px'])-mean(b['px'])
                      for m,b in zip(items,reference,strict=True)])
    return dict(clips=len(items),steps=len(px),mean=mean(px),end=mean(goals),p95=p95(px),
                step_px=mean(step),step_p95=p95(step),jumps=int(jumps.sum()),
                jumps_rate=mean(jumps),jumps_at_accept=int((jumps&accept).sum()),
                relative_pct=relative(mean(px),mean(ref)),p95_relative_pct=relative(p95(px),p95(ref)),
                improved_clips=int((delta<0).sum()),worsened_clips=int((delta>0).sum()),
                worst_clip_delta=float(delta.max()),**acceptance(px,ref,accept))


def summarize(rows, items, reference):
    result = base.summarize(rows,items)
    result.update(metrics(items,reference))
    px,ref,accept = (np.concatenate([m[key] for m in stream])
                     for key,stream in [('px',items),('px',reference),('accept',items)])
    if 'safe' in rows[0]:
        safe = np.concatenate([r['safe'] for r in rows])
        result.update(infeasible_steps=int((~safe).sum()),infeasible=mean(px[~safe]),
                      feasible_relative_pct=relative(mean(px[safe]),mean(ref[safe])),
                      feasible_matches=acceptance(px[safe],ref[safe],accept[safe]))
    dist = np.concatenate([r['distance'] for r in rows])
    for lo,hi in zip(base.BINS[:-1],base.BINS[1:],strict=True):
        mask = (dist>=lo)&(dist<hi)
        result['by_net_distance_l'][str(lo)].update(
            acceptance(px[mask],ref[mask],accept[mask]))
    return result


def contrast(rows, items, reference):
    result = base.compare(rows,items,reference)
    gain = result['reduction_pct']
    result['relative_pct'] = -gain if gain is not None else None
    for label,key in [('step_px','step'),('jumps_rate','jump')]:
        result[label] = base.h.paired(rows,[m[key] for m in items],[m[key] for m in reference])
    result['end'] = base.h.paired(rows,[m['px'][-1:] for m in items],
                                 [m['px'][-1:] for m in reference])
    return result


def sleep_scores(rows, streams):
    """All 18 stationary clips, with separate endpoint and full-path statistics."""
    indices = [i for i,r in enumerate(rows) if r['kind']=='sleep']
    selected = [rows[i] for i in indices]
    if any(np.any(r['distance']>1.e-6) for r in selected):
        raise ValueError('Stationary trials include motion')
    by_duration = {str(sec):[i for i,r in enumerate(selected) if r['n']==sec*15]
                   for sec in (30,60,120)}
    if len(selected)!=18 or any(len(ix)!=6 for ix in by_duration.values()):
        raise ValueError('Expected six stationary clips at each duration')
    ref = [streams['M0'][i] for i in indices]
    result, effects = {}, {}
    for arm,stream in streams.items():
        items = [stream[i] for i in indices]
        detail = metrics(items,ref)
        detail['duration'] = {s:metrics([items[i] for i in ix],[ref[i] for i in ix])
                              for s,ix in by_duration.items()}
        detail['per_clip'] = [
            dict(index=indices[i],seed=r['seed'],seconds=r['n']//15,
                 **metrics([items[i]],[ref[i]])) for i,r in enumerate(selected)]
        result[arm] = detail
        if arm!='M0':
            effects[arm+'-M0'] = contrast(selected,items,ref)
    return result,effects


def score_split(folder, split):
    rows = []
    streams = {arm:[] for arm in ARMS}
    replay = {}
    for i in range(base.COUNTS[split]):
        file = base.paths.path(folder/split,i)
        original = base.paths.path(base.OUT/'pred'/split,i)
        try:
            row = base.scene(split,i)
            with np.load(file) as pred, np.load(original) as old:
                if int(pred['seed'])!=row['seed'] or int(old['seed'])!=row['seed']:
                    raise ValueError('Seed mismatch')
                diff = replay_error(pred,old,row['cluster']>=0)
                for key,err in diff.items():
                    replay[key] = max(err,replay.get(key,0.))
                for arm in ARMS:
                    streams[arm].append(measure(row,pred,arm))
            rows.append(row)
        except Exception as exc:
            raise ValueError(f'Cannot score {file}') from exc
    ref = streams['M0']
    stats = {a:summarize(rows,v,ref) for a,v in streams.items()}
    effects = {a+'-M0':contrast(rows,v,ref) for a,v in streams.items() if a!='M0'}
    sleeps = sleep_scores(rows,streams) if split=='long' else ({},{})
    return stats,effects,replay,sleeps


def score(folder=OUT/'pred',splits=tuple(base.COUNTS)):
    if len(set(splits))!=len(splits):
        raise ValueError('Choose each split once')
    result = dict(arms=ARMS,splits=splits,offline_only=['O'],unit_px=base.geo.DISPLAY,
                  jump_px=JUMP_PX,resamples=base.h.RESAMPLES,seed=base.h.SEED,
                  contrasts={},replay_max_component_px={},sleep={},sleep_contrasts={})
    for split in splits:
        stats,effects,replay,sleeps = score_split(folder,split)
        result[split] = stats
        result['contrasts'][split] = effects
        result['replay_max_component_px'][split] = replay
        if split=='long':
            result['sleep'],result['sleep_contrasts'] = sleeps
        print(split,{a:round(v['mean'],4) for a,v in stats.items()},'replay',replay,flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=OUT/'pred')
    parser.add_argument('--splits',nargs='+',choices=tuple(base.COUNTS),default=tuple(base.COUNTS))
    parser.add_argument('--output',type=Path,default=OUT/'scores.json')
    args = parser.parse_args()
    report = score(args.folder,args.splits)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.output.with_suffix('.part.json')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(args.output)
