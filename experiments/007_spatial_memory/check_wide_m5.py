"""Follow-up W. Compare direct desk alignment without the two prior-distance checks."""
import json
import cv2
import numpy as np
import torch

if __package__:
    from . import base_m, benchmark_m5 as bench, score_m5 as scoring, view_m5 as model, wide_m5
else:
    import base_m, benchmark_m5 as bench, score_m5 as scoring, view_m5 as model, wide_m5

geo,paths = model.geo,model.paths


def read(split,i):
    with np.load(paths.path(base_m.OUT/'base'/split,i)) as old, np.load(
            paths.path(wide_m5.ROOT/split,i)) as w:
        ok = w['wide_ok']
        chart = w['wide']
        xy = old['M0'].astype(float)
        if int(w['seed'])!=int(old['seed']) or ok.shape!=(len(xy)-1,):
            raise ValueError('Incorrect reference archive')
        xy[np.flatnonzero(ok)+1] = model.transform(chart[ok],old['first'][1:][ok])
        return int(old['seed']),xy,ok


def collect(split,i):
    seed,xy,ok = read(split,i)
    row = scoring.base.scene(split,i)
    main,product = scoring.cohorts(row)
    if seed!=row['seed']:
        raise ValueError('Incorrect trajectory')
    items = dict(main=main,product=product,cluster=row['cluster'],accept=ok,
                 sleep=row['kind']=='sleep',previous=np.r_[False,ok[:-1]])
    with np.load(paths.path(model.OUT/'pred'/split,i)) as p:
        items.update(hard=geo.norm(p['A_origin']-p['true_origin'])>9.)
        for k,track in [('A',p['A']),('G',p['G']),('W',xy)]:
            items[k] = scoring.base.measurement(dict(row,cluster=-1),{'W_raw':track},'W_raw')
    return items


def report(rows):
    if not rows:
        return dict(clips=0,steps=0)
    accept = np.concatenate([r['accept'] for r in rows])
    hard = np.concatenate([r['hard'] for r in rows])
    result = dict(clips=len(rows),steps=len(accept),accepted=int(accept.sum()),
                  hard=int(hard.sum()),hard_accepted=int((accept&hard).sum()))
    previous = np.concatenate([r['previous'] for r in rows])
    jump = np.concatenate([r['W']['step'] for r in rows])>scoring.JUMP_PX
    result['transitions'] = {}
    for k,mask in dict(enter=accept&~previous,leave=previous&~accept,
                       stay=accept&previous,skip=~accept&~previous).items():
        result['transitions'][k] = dict(steps=int(mask.sum()),jumps=int((mask&jump).sum()))
    result['jump_clips'] = int(sum((r['W']['step']>scoring.JUMP_PX).any() for r in rows))
    for a in 'AGW':
        px,step,lengths = [np.concatenate([r[a][k] for r in rows]) for k in ('px','step','lengths')]
        result[a] = dict(mean=float(px.mean()),p95=float(np.percentile(px,95)),
                         mean_l=float(lengths.mean()),step_px=float(step.mean()),
                         jumps=int((step>scoring.JUMP_PX).sum()),
                         hard_px=scoring.base.mean(px[hard]),max_step=float(step.max()))
    for a in 'AG':
        result['W-'+a] = scoring.base.h.paired(rows,[r['W']['px'] for r in rows],
                                               [r[a]['px'] for r in rows])
    return result


class WideStream(bench.Stream):
    def reset(self,rgb,click):
        super().reset(rgb,click)
        self.ref = wide_m5.Wide(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))


@torch.inference_mode()
def timing():
    bench.vision_g.prepare()
    player = WideStream('G')
    elapsed,errors = [],[]
    for i in (bench.prior.WARMUP,*bench.prior.CLIPS):
        with np.load(paths.source('val',i)) as z:
            cmd = z['actions'].astype(float)/geo.NOMINAL
            dt,path = bench.prior.replay(player,z['rgb'],z['xy'][0],cmd)
        if i==bench.prior.WARMUP:
            continue
        _,offline,ok = read('val',i)
        np.testing.assert_array_equal(player.accept,ok)
        elapsed.append(dt[1:])
        errors.append(geo.norm(path-offline))
    maximum = float(np.max(errors))
    if maximum>=.005:
        raise ValueError('Non-reproducible reference result')
    return dict(steps=bench.prior.latency(np.concatenate(elapsed)),max_delta=maximum)


if __name__=='__main__':
    primary = json.loads((model.OUT/'scores.json').read_text())
    out = dict(exploratory=True,studied_after_main=True)
    for split in model.SPLITS:
        rows = [collect(split,i) for i in range(scoring.base.COUNTS[split])]
        out[split] = {}
        for key in ('all','main','product'):
            sub = report([r for r in rows if key=='all' or r[key]])
            out[split][key] = sub
            if sub['steps']!=primary[split][key]['steps']:
                raise ValueError('Missing steps')
            if sub['steps']:
                for arm in 'AG':
                    np.testing.assert_allclose(sub[arm]['mean'],primary[split][key][arm]['mean'])
        if split=='long':
            for setting in ('sleep','moving'):
                out[split][setting] = report([r for r in rows if r['main'] and
                                               r['sleep']==(setting=='sleep')])
        m = out[split]['main']
        print(split,m['steps'],m['accepted'],m['hard_accepted'],m['W'],flush=True)
    out['timing'] = timing()
    (model.OUT/'wide.json').write_text(json.dumps(out,indent=2,allow_nan=False))
