"""Evaluate locked 007-K heads on clean RGB features. The evaluator reads labels separately."""
import argparse
import time
import numpy as np
import torch

if __package__:
    from . import (data_h, infer_h, prepare_j, projection_k as k, score_j, score_k,
                   tracks_h as paths, train_h, train_k, vision_g)
else:
    import data_h, infer_h, prepare_j, projection_k as k, score_j, score_k
    import tracks_h as paths, train_h, train_k, vision_g


@torch.inference_mode()
def predict(models, rows):
    batch = data_h.stack(rows, 'cuda')
    out = [dict() for _ in rows]
    for arm,model in models.items():
        xy, conf = infer_h.prediction(model, 'H3', batch)
        for item, row, p, c in zip(out,rows,xy,conf,strict=True):
            inside = (p[1:]>=0).all(1) & (p[1:]<=[639,359]).all(1)
            item[arm] = p
            item[arm+'_conf'] = np.r_[np.float32(1.),c]
            item[arm+'_valid'] = np.r_[True,inside & (row['cue'][:,0]>=6/32) & (c>=.05)]
    return out


def main(seeds):
    vision_g.prepare()
    if seeds[0]!=70801 or len(set(seeds))!=len(seeds):
        raise ValueError("Start with the primary locked seed 70801 and supply distinct replications")
    timer = time.perf_counter()
    models = {}
    probe, replication = {}, {}
    for seed in seeds:
        folder = k.OUT/f'seed_{seed}'
        models[seed] = {arm:train_k.restore(folder,arm,'cuda') for arm in 'ABCD'
                        if arm!='A' or seed==seeds[0]}
        if seed!=seeds[0]:
            models[seed]['A'] = models[seeds[0]]['A']
        print('Verified',seed)
    for split in ('val','test','unseen','fresh'):
        probe[split] = {'H3': k.diagnose(models[70801]['A'],split)}
        for seed in seeds:
            probe[split][str(seed)] = k.diagnose(models[seed]['B'],split)
        print('Projection', split, {k:round(d['all']['mean'],3) for k,d in probe[split].items()})
    train_h.json_write(k.OUT/'geometry.json',probe)
    for split in score_j.SPLITS:
        size = {'long':1, 'reglong':4}.get(split,16)
        collected = {s:{a:[] for a in 'ABCD'} for s in seeds}
        for first in range(0,k.COUNTS[split],size):
            ids = range(first, min(k.COUNTS[split],first+size))
            rows = [prepare_j.sample(split,i,supervision=False) for i in ids]
            outputs = {s:predict(m,rows) for s,m in models.items()}
            for j,i in enumerate(ids):
                with np.load(prepare_j.source(split,i)) as labels:
                    row = score_j.labels(split,i,labels)
                for seed,streams in outputs.items():
                    dest = k.OUT if seed==70801 else k.OUT/f'seed_{seed}'
                    paths.save(paths.path(dest/'pred'/split,i),**streams[j])
                    for a in 'ABCD':
                        collected[seed][a].append(score_k.prediction(row,streams[j],a))
        report = {str(s):{a:score_j.summarize(rows)[0] for a,rows in bank.items()}
                  for s,bank in collected.items()}
        replication[split] = report
        train_h.json_write(k.OUT/'replication.json',replication)
        print('Evaluated',split,{s:[round(d['mean'],3) for d in m.values()]
                                 for s,m in report.items()},round(time.perf_counter()-timer,1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[70801,70802,70803])
    main(parser.parse_args().seeds)
