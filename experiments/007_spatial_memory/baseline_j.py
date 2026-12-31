"""J0 replay on the locked H3 cached observations. No weight or input changes."""
import json
import time
import numpy as np
import torch
if __package__:
    from . import data_h, runtime_h, tracks_h as h, vision_g
else:
    import data_h, runtime_h, tracks_h as h, vision_g


@torch.inference_mode()
def main():
    vision_g.prepare()
    torch.set_num_threads(2)
    model = runtime_h.restore(h.OUT, 'H3', 'cuda')
    root = h.ROOT / 'composite_j'
    root.mkdir(exist_ok=True)
    report = {}
    timer = time.perf_counter()
    for split, batch_size in [('test',16), ('unseen',16), ('long',1), ('reg',16), ('reglong',4)]:
        largest, errors = 0., []
        for i in range(0,h.COUNTS[split],batch_size):
            ids = range(i,min(h.COUNTS[split],i+batch_size))
            data = [data_h.sample(h.OUT,split,j,supervision=False) for j in ids]
            xy = model(data_h.stack(data,'cuda'),'H3')[0].cpu().numpy()
            for j, estimate in zip(ids,xy):
                with np.load(h.path(h.OUT/'pred'/split,j)) as f:
                    largest=max(largest,float(np.abs(estimate-f['H3'][1:]).max()))
                with np.load(h.source(split,j)) as f:
                    truth=f['xy']
                    if truth.ndim==3:
                        truth=truth[3]
                    errors.append(np.linalg.norm(truth[1:]-estimate,axis=-1))
        err=np.concatenate(errors)
        report[split]=dict(max_abs_px=largest,mean=float(err.mean()),p95=float(np.percentile(err,95)),
                          steps=len(err),passed=bool(largest<.005 and np.isfinite(err).all()))
        print(split,report[split],round(time.perf_counter()-timer,1),flush=True)
        (root/'j0.json').write_text(json.dumps(report,indent=2))
    assert all(row['passed'] for row in report.values())


if __name__=='__main__':
    main()
