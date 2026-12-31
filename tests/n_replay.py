"""Run python -B -m tests.n_replay for the offline 007-N CUDA regression."""
from types import SimpleNamespace
import json
import numpy as np

from runtime.main import Archive, OUT, Session, localization


def check(model,clip,route):
    archive = Archive(clip,route)
    opt = SimpleNamespace(mode='replay',grid=False,radius=int(route[1]),check_routes=False)
    session = Session(opt,model)
    # Use simulation time. This regression makes no throughput claims.
    for i,rgb in enumerate(archive.rgb):
        archive.index = i
        session.process(i/15.,rgb,archive)
    rows = session.rows
    expected = np.load(OUT.parent/'smooth_m6'/'pred'/route/f'group_{clip:04d}.npz')
    with expected:
        report = dict(clip=clip,route=route,steps=len(rows)-1,
            peak_l=max(r['distance'] for r in rows),
            max_delta_px=max(r['replay_delta'] for r in rows),
            mismatched_accepts=int(np.count_nonzero(expected['accept']!=[r['accepted'] for r in rows[1:]])),
            mismatched_confirmations=int(np.count_nonzero(expected['confirmed']!=[r['confirmed'] for r in rows[1:]])),
            mean_error_px=float(np.mean([np.linalg.norm(np.subtract(r['D'],r['label'])) for r in rows[1:]])))
    print(report,flush=True)
    return report


if __name__=='__main__':
    model = localization.Localizer()
    results = [check(model,6,route) for route in ('r6','r8')]
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'replay_check.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for r in results:
        if r['max_delta_px']>.001 or r['mismatched_accepts'] or r['mismatched_confirmations']:
            raise AssertionError('Live estimator diverged from archived M6-D')
