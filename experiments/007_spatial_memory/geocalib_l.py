"""P4. Estimate camera intrinsics and gravity from immutable RGB first frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

if __package__:
    from . import prepare_j
else:
    import prepare_j

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/007_spatial_memory/perspective_l/geocalib'
WEIGHTS = ROOT/'models/geocalib/pinhole.tar'
SHA = '86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac'
SPLITS = ('val','test','unseen','long','fresh')


def first(path):
    with zipfile.ZipFile(path) as z, z.open('rgb.npy') as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(path)
        shape, order, dtype = np.lib.format.read_array_header_1_0(f)
        if order or dtype!=np.uint8 or shape[1:]!=(360,640,3):
            raise ValueError(path)
        return np.frombuffer(f.read(360*640*3),np.uint8).reshape(360,640,3).copy()


def run(out,splits,device):
    sys.path[:0]=[str(ROOT/'third_party/GeoCalib'),str(ROOT/'.cache/geocalib-py310')]
    import torch
    from geocalib.extractor import GeoCalib
    torch.set_num_threads(2)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=SHA:
        raise ValueError('P4 checkpoint mismatch')
    net=GeoCalib(weights=str(WEIGHTS)).requires_grad_(False).eval().to(device)
    out.mkdir(exist_ok=True,parents=True)
    print('GeoCalib pinhole',torch.__version__,device)
    start=time.perf_counter()
    cache={}
    for split in splits:
        rows=[]
        for i in range(prepare_j.COUNTS[split]):
            image=first(prepare_j.source(split,i))
            key=hashlib.sha256(image).hexdigest()
            reused=key in cache
            if not reused:
                then=time.perf_counter()
                x=torch.from_numpy(image).to(device).permute(2,0,1).float().div_(255)
                # calibrate uses explicit geometric optimization with a frozen network.
                result=net.calibrate(x,camera_model='pinhole')
                # GeoCalib reports the up direction. A horizontal tabletop has
                # its inward normal in the opposite direction in camera space.
                normal=-result['gravity'].vec3d[0].cpu().numpy().astype(float)
                K=result['camera'].K[0].cpu().numpy().astype(float)
                # GeoCalib places the principal point at half width and height.
                K[:2,2]-=.5
                ok=np.isfinite(K).all() and np.isfinite(normal).all() and normal[2]>.10 and min(K[0,0],K[1,1])>0
                cache[key]=dict(normal=normal,K=K,ok=bool(ok),total_ms=1000*(time.perf_counter()-then))
                if i==0:
                    print(split,'first estimate',cache[key])
            rows.append(dict(cache[key],rgb_hash=key,reused=reused))
            if (i+1)%32==0:
                print(split,i+1,round(time.perf_counter()-start,1),'s')
        dest=out/(split+'.npz')
        tmp=dest.with_suffix('.partial.npz')
        np.savez(tmp,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        tmp.replace(dest)
        print(split,'usable',sum(r['ok'] for r in rows),'/',len(rows))
    elapsed=[r['total_ms'] for r in cache.values()][8:]
    report=dict(sha256=SHA,model='GeoCalib pinhole v1.0',torch=torch.__version__,
                splits=splits,device=device,unique=len(cache),median_ms=float(np.median(elapsed)),
                p95_ms=float(np.percentile(elapsed,95)),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=SPLITS)
    a=p.parse_args()
    run(a.out,a.splits,a.device)
