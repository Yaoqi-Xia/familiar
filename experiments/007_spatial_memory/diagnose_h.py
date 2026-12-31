"""Post-lock, simulator-only decomposition and independent seed comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

if __package__:
    from . import agent_h, data_h, runtime_h, score_h, tracks_h as paths, vision_g
else:
    import agent_h, data_h, runtime_h, score_h, tracks_h as paths, vision_g


def compare(rows,a,b,mask=None):
    err=lambda k:[r[k] for r in rows]
    return score_h.paired(rows,err(a),err(b),mask=mask)


@torch.inference_mode()
def anatomy(out):
    """Intervene on geometry at the readout only. No modified data enter an eligible arm."""
    net=runtime_h.restore(out,'H4','cuda')
    saved=[]
    for i in range(paths.COUNTS['test']):
        row=data_h.sample(out,'test',i,supervision=False)
        with np.load(paths.source('test',i)) as f:
            target=f['xy'][1:]
            mat=f['H']
            pair=int(f['pair'])
            mask=((f['anchor'][1:]<0)|(f['anchor'][1:]>[639,359])).any(-1)
        # Generate the metric readout of the first camera from simulator poses.
        zinv=np.linalg.inv(mat[0])[2]@np.array([319.5,179.5,1.])
        K=mat[0].copy()
        K[:2]-=data_h.CENTER[:,None]*K[2]
        ideal=torch.tensor(K[:,:2].T.reshape(6)*.01*zinv,device='cuda',dtype=torch.float32)
        learned=net.space.geometry(torch.tensor(row['visual'][0],device='cuda'))[0]
        start=torch.tensor(row['start'],device='cuda')
        travel=torch.tensor(row['motion'],device='cuda',dtype=torch.float32).cumsum(0)
        to_chart=lambda m:agent_h.project(agent_h.local_position(start,m)+travel,m)
        predicted=to_chart(learned)
        actual=to_chart(ideal)
        tracked=torch.tensor(row['chart'][:,1],device='cuda')
        oracle=torch.tensor(mat[1:]@np.linalg.inv(mat[0]),device='cuda',dtype=torch.float32)
        def warp(matrix,p):
            return agent_h.apply_chart(matrix,p).cpu().numpy()
        plain=warp(tracked,predicted)
        with np.load(paths.path(out/'pred'/'test',i)) as f:
            cases={key:f[key][1:] for key in ('H4','H3','H2','short_only','no_agent','noread')}
        correction=cases['H4']-plain
        cases.update(plain=plain,correct_scale=warp(tracked,actual)+correction,
                     correct_registration=warp(oracle,predicted)+correction,
                     initial_projection_only=warp(oracle,predicted),
                     registration_only=warp(tracked,actual),
                     both_ideal=warp(oracle,actual),both_corrected=warp(oracle,actual)+correction)
        errors={k:np.linalg.norm(x-target,axis=1) for k,x in cases.items()}
        saved.append(dict(cluster=pair if pair>=0 else -i-1,n=len(mask),exit=mask,**errors))
    summary={}
    for k in errors:
        d=np.concatenate([r[k] for r in saved])
        sel=np.concatenate([r['exit'] for r in saved])
        summary[k]=dict(mean=float(d.mean()),p95=float(np.percentile(d,95)),exit=float(d[sel].mean()))
    if summary['both_ideal']['p95']>.01:
        raise ValueError('Geometry self-check failed')
    for a,b in [('short_only','H4'),('no_agent','H3'),('noread','H4'),('plain','H4'),
                ('correct_scale','H4'),('correct_registration','H4')]:
        summary[a+'_minus_'+b]=compare(saved,a,b)
    return summary


def replicate(out):
    summary={}
    for seed in (70801,70802,70803):
        lock=json.loads((out/f'seed_{seed}'/'selection.json').read_text())
        folder=out/('pred' if seed==70801 else f'rep_{seed}')
        result={'winner':lock['winner']}
        for split in ('test','unseen','reg','long','reglong'):
            errors={arm:[] for arm in agent_h.ACTIVE}
            masks=[]
            for i in range(paths.COUNTS[split]):
                with np.load(paths.source(split,i)) as f:
                    gt=f['xy']
                    anchor=gt[1] if gt.ndim==3 else f['anchor']
                    if gt.ndim==3:
                        gt=gt[3]
                    mask=((anchor[1:]<0)|(anchor[1:]>[639,359])).any(-1)
                    masks.append(mask)
                with np.load(paths.path(folder/split,i)) as f:
                    for arm in errors:
                        errors[arm].append(np.linalg.norm(f[arm][1:]-gt[1:],axis=-1))
            result[split]={}
            sel=np.concatenate(masks)
            for arm,d in errors.items():
                dist=np.concatenate(d)
                result[split][arm]=dict(mean=float(dist.mean()),p95=float(np.percentile(dist,95)),
                                       exit=float(dist[sel].mean()) if sel.any() else None)
        summary[str(seed)]=result
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=paths.OUT)
    p.add_argument('--seeds',action='store_true')
    a=p.parse_args()
    vision_g.prepare()
    item=replicate(a.out) if a.seeds else anatomy(a.out)
    txt=json.dumps(item,indent=2,allow_nan=False)
    (a.out/('replication.json' if a.seeds else 'diagnostics.json')).write_text(txt)
    for k,v in item.items():
        print(k,v if not a.seeds else (v['winner'],{x:round(y['mean'],3) for x,y in v['test'].items()}))
