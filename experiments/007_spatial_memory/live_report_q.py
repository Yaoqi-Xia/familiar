"""Plot numeric score traces only for completed, operator-started Q checks."""
import argparse
import json
import numpy as np
from runtime.world_q import OUT


def plot(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    info = json.loads((folder/'results.json').read_text(encoding='utf8'))
    trial = info['summary']
    if 'device' not in trial['source'] or not trial['trial_completed']:
        raise ValueError('Expected a complete guided hardware session')
    rows = [json.loads(v) for v in (folder/'frames.jsonl').read_text(encoding='utf8').splitlines()]
    valid = [v['world'] for v in rows if v['world']['fresh']]
    assert all(r['placed'] and r['epoch']==rows[-1]['epoch'] for r in rows)
    assert len(valid)==len({v['source_id'] for v in valid})
    t = np.array([v['source_t'] for v in valid])-rows[0]['t']
    scores = np.array([v['peak'][0] for v in valid])*100
    intervals = [(0,6,'empty','Empty'),(6,24,'turns','Turn and return'),(24,34,'place','Place cup'),
                 (34,44,'hold','Hold'),(44,52,'remove','Remove'),(52,60,'clear','Empty')]
    navy,teal,orange,slate = '#112B3B','#007F76','#BE5318','#4D6475'
    fig,ax = plt.subplots(figsize=(12,4.65))
    fig.subplots_adjust(left=.06,right=.977,top=.735,bottom=.19)
    fig.text(.043,.887,'Real desk    /    Predicted risk one body length ahead',fontsize=18,color=navy,weight='bold')
    fig.text(.045,.811,'Q-C    •    One 60-second trial    •    Phases indicate operator prompts',fontsize=11,color=slate)
    fig.text(.753,.82,'●  Obstacle',weight='bold',fontsize=11,color=teal)
    fig.text(.868,.82,'●  Edge',weight='bold',fontsize=11,color=orange)
    for i,(a,b,k,label) in enumerate(intervals):
        shade = '#FDF1E3' if k=='hold' else ('#EBF5F3' if k in ('empty','clear') else '#F4F7FA')
        ax.axvspan(a,b,color=shade)
        ax.axvline(a,linewidth=.9,color='white')
        ax.text(.5*(a+b),103,label,ha='center',color=navy,fontsize=10,weight='bold')
    ax.axhline(50,ls='--',lw=1.,color=slate)
    for i,c in enumerate([teal,orange]):
        ax.plot(t,scores[:,i],color=c,lw=1.9)
    ax.set(xlim=(0,60),ylim=(0,113),yticks=[0,25,50,75,100],xticks=np.arange(0,61,5))
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=slate,labelsize=10,pad=5)
    fig.text(.044,.055,'Time in seconds    /    Each score is the maximum across four planned steps. The 50-point line is the decision threshold.',color=slate,fontsize=10)
    fig.savefig(folder/'scores.png',dpi=128)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    args = parser.parse_args()
    plot(OUT/'live'/args.folder)
