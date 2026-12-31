"""Apply the 007-M spatial gates and audit frozen replay coverage."""
import json
import numpy as np

if __package__:
    from . import replay_m as runner
else:
    import replay_m as runner

OUT = runner.OUT
TARGETS = dict(mean=9.,mean_l=.35,p95=28.,exit=25.,matched=4.5,long_mean=10.)
ADVANCED = dict(mean=5.,mean_l=.2,p95=15.,exit=6.,matched=3.,long_mean=8.)


def review(s, lock, timings):
    if lock['sources'] != runner.version():
        raise ValueError('Source changed after locking')
    if set(s['splits'])!=set(runner.base_m.SPLITS):
        raise ValueError('Incomplete evaluation')
    totals = {k:sum(s[part]['M0'][k] for part in s['splits']) for k in ('clips','steps')}
    if totals!={'clips':592,'steps':102624}:
        raise ValueError('Incorrect coverage')
    primary = lock['primary']
    out = dict(primary=primary,**totals,thresholds=TARGETS,advanced_thresholds=ADVANCED,
               minimum_fps=30.,advanced_fps=60.,arms={})
    for a in ('M0','B','C','R','D'):
        for split in s['splits']:
            if s[split][a]['steps']!=s[split]['M0']['steps']:
                raise ValueError('Excluded predictions')
        v = {key:s['test'][a][key] for key in TARGETS if key!='long_mean'}
        v['long_mean'] = s['long'][a]['mean']
        checks = {k:v[k]<threshold for k,threshold in TARGETS.items()}
        advanced = {k:v[k]<threshold for k,threshold in ADVANCED.items()}
        effect = {split:s['contrasts'][split][a+'-M0'] for split in ('test','fresh','long')} if a!='M0' else {}
        stability = {split:{k:effect[split][k] for k in ('delta','ci95','jumps_rate','step_px')}
                     for split in effect}
        fps = timings[a]['steps']['fps'] if a in timings else None
        record = dict(values=v,stage=checks,advanced=advanced,spatial_pass=all(checks.values()),
                      fps=fps,throughput_pass=None if fps is None else fps>=30.,comparisons=stability)
        if effect:
            record.update(both_short_lower=all(effect[k]['delta']<0 for k in ('test','fresh')),
                          both_short_ci_below_zero=all(effect[k]['ci95'][1]<0 for k in ('test','fresh')))
        out['arms'][a] = record
    return out


def audit():
    read = lambda name:json.loads((OUT/name).read_text())
    s,lock = read('scores.json'),read('lock.json')
    timings = {a:read('benchmark_'+a+'.json')[a] for a in ('P1','M0','C','D')}
    out = review(s,lock,timings)
    out['timing_arms'] = {a:{k:t[k] for k in ('steps','full','peak_allocated_mib','parameters')}
                          for a,t in timings.items()}
    out['max_m0_difference'] = max(max(v.values()) for v in s['replay_max_component_px'].values())
    out['max_size_difference'] = max(read('base/'+k+'.json')['max_px']['M0_size'] for k in s['splits'])
    if not np.isfinite(out['max_m0_difference']) or out['max_m0_difference']>=.005:
        raise ValueError('M0 diverged')
    (OUT/'acceptance.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out['primary'],{a:v['spatial_pass'] for a,v in out['arms'].items()})


if __name__=='__main__':
    audit()
