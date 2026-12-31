"""Rebuild the small offline metrics report and route figure from 007-P logs."""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2]/'runs/007_spatial_memory/world_p'


def chart():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scenarios = [('plane','Empty desk'),('dynamic','Object removed'),('single','Fixed obstacle')]
    data = [json.loads(p.read_text()) for p in sorted((OUT/'routes/episodes').glob('*.json'))]
    assert len(data)==256
    navy,teal,slate,light,muted = '#152D42','#067B74','#52657A','#DAE9EB','#F0F5F6'
    fig,axes = plt.subplots(1,3,figsize=(13,4.6),sharey=True)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.061,right=.98,top=.66,bottom=.19,wspace=.12)
    fig.text(.034,.895,'When does the fox reach the goal?',size=20,weight='bold',color=navy)
    fig.text(.035,.822,'Body-aligned RGB  /  Seed 71001  /  Each thin line follows one trial. The thick line shows the median.',size=11,color=slate)
    for ax,(case,label) in zip(axes,scenarios):
        group = [d['arms']['B'] for d in data if d['case']==case]
        assert len(group)==32
        x = np.array([v['path'] for v in group])[:,:,0]
        t = np.arange(x.shape[1])/5
        if case=='dynamic':
            ax.axvspan(2,6,color='#FFEFCE')
            ax.text(4,5.15,'Blocked',ha='center',fontsize=10,color='#874517')
        if case=='single':
            ax.axvspan(0,10,color='#FFF6E5')
        ax.plot(t,x.T,color=teal,lw=1.,alpha=.12)
        ax.plot(t,np.median(x,axis=0),color=teal,lw=3)
        ax.axhline(6,color=slate,lw=1,ls='--')
        ax.set(xlim=(0,10),ylim=(-.25,6.4),xticks=range(0,11,2),yticks=range(0,7,2))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=light,linewidth=1)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color(light)
        ax.tick_params(axis='both',length=0,labelsize=10,colors=slate,pad=6)
        ax.set_title(label,loc='left',fontsize=13,fontweight='bold',color=navy,pad=12)
        ax.set_title(f"{sum(v['success'] for v in group)} / 32",loc='right',
                     fontsize=13,fontweight='bold',color=teal,pad=12)
    axes[0].set_ylabel('Progress toward goal (L)',color=slate,labelpad=8)
    fig.text(.035,.053,'Time in seconds     /     Dashed line = 6 L goal     /     Counts show safe arrivals without the MoGe guard.',size=10,color=slate)
    fig.savefig(OUT/'routes/progress.png',dpi=135)
    plt.close(fig)


def features(d):
    return dict(one=d['one']['xy'],deg=d['one']['deg'],four=d['horizon']['4']['xy'],
                eight=d['horizon']['8']['xy'],sixteen=d['horizon']['16']['xy'],
                precision=d['one']['contact']['precision'],recall=d['one']['contact']['recall'],
                edge=d['one']['edge']['recall'],accuracy=d['one']['accuracy'],
                first=d['slices']['before_any_contact']['contact']['recall'],
                new=d['slices']['first_free_history']['contact']['recall'],
                new_edge=d['slices']['first_free_history']['edge']['recall'],
                branches=d['branches']['accuracy'],moving=d['directions']['accuracy'],
                mixed=d['mixed_all_correct'],spawn_pp=d['spawn']['mean_absolute_pp'],
                gain=d['latent']['improvement'],shuffle=d['latent']['shuffle_rise'],
                cold=d['memory_reset']['xy'],wrong_view=d['shuffled_rgb_reset']['xy'],
                wrong_action=d['action_shuffled']['xy'],z_std=d['latent']['code_std'])


def summary():
    folder = OUT/'models'
    metrics = {p.stem:features(json.loads(p.read_text())) for p in sorted(folder.glob('*.json'))}
    pairs = {}
    for view in ['B','A']:
        rows = [metrics[f'{view}_E_{i}'] for i in range(71001,71004)]
        def reduce(fn):
            return {k:float(fn([r[k] for r in rows])) for k in rows[0]}
        pairs[view] = dict(mean=reduce(np.mean),minimum=reduce(np.min),maximum=reduce(np.max))
    logs = {}
    for name in metrics:
        curve = [json.loads(line) for line in (folder/f'{name}.jsonl').read_text().splitlines()]
        logs[name] = [dict(steps=max(x['step'] for x in curve if x['stage']==stage),
                           selected=max(x['step'] for x in curve if x['stage']==stage and x['saved']))
                      for stage in (1,2)]
    routes = json.loads((OUT/'routes/scores.json').read_text())['overall']
    s = pairs['B']['mean']
    b = metrics['B_E_71001']
    direct_gain = 1-b['four']/metrics['B_B_71001']['four']
    checks = dict(one=s['one']<=.05,four=s['four']<=.20,eight=s['eight']<=.5,
                  angle=s['deg']<=3,precision=s['precision']>=.90,recall=s['recall']>=.95,
                  edge=s['edge']>=.98,branches=s['branches']>=.90,moving=s['moving']>=.90,
                  copy=s['gain']>=.30,shuffle=s['shuffle']>=.20,spawn=s['spawn_pp']<=5,
                  direct=direct_gain>=.1)
    for arm in ('B','B_guard'):
        row = routes[arm]
        checks[arm] = dict(collisions=row['hit']<=10,edge=row['edge_case_breaches']==0,
                           arrivals=row['safe_arrivals']>=140)
    report = dict(primary='B_E_71001',models=metrics,paired=pairs,training=logs,
                  matched_direct_gain=direct_gain,checks=checks)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(mean={k:v['mean'] for k,v in pairs.items()},checks=checks)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chart-only',action='store_true')
    options = parser.parse_args()
    chart()
    if not options.chart_only:
        summary()
