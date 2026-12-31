"""007-Q. Aggregate the fixed gates and draw measured single-obstacle trajectories."""
import json
import argparse
import hashlib
import numpy as np
from runtime.world_q import OUT
from .scene_o import Scene


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def trajectory_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch
    paths = sorted((OUT/'routes/episodes').glob('*.json'))
    rows = [load(p) for p in paths]
    cases = [r for r in rows if r['case']=='single']
    assert len(cases)==32
    groups = [[],[],[]]
    for row in cases:
        trial = row['arms']['C']
        groups[0 if trial['success'] else 1 if trial['hit'] else 2].append(row)
    navy,gray = '#112B3B','#4F6678'
    fig,axes = plt.subplots(1,3,figsize=(13.5,4.7))
    fig.subplots_adjust(left=.035,right=.97,top=.68,bottom=.21,wspace=.13)
    fig.text(.035,.883,'Does the fox go around a fixed obstacle?',size=20,weight='bold',color=navy)
    fig.text(.035,.805,'Q-C without a guard    /    32 held-out desks    /    First trial of each outcome by scene ID',size=11,color=gray)
    for ax,rows,label,color in zip(axes,groups,['Safe arrival','Collision','Other miss'],
                                 ['#007C73','#C34D33','#9F670B']):
        row = rows[0]
        scene = Scene(row['index'])
        ax.set_title(label,loc='left',fontweight='bold',color=color,size=13,pad=12)
        ax.set_title(f'{len(rows)} / 32',loc='right',color=navy,fontweight='bold',size=13,pad=12)
        ax.set_aspect('equal')
        ax.set_facecolor('#F3F6F8')
        for prop in scene.props:
            for gap,shade in [(.5,'#CAD6DF'),(0.,'#5F7586')]:
                if prop.round:
                    shape = Circle((prop.x,prop.y),prop.rx+gap,color=shade)
                else:
                    shape = FancyBboxPatch((prop.x-prop.rx-gap,prop.y-prop.ry-gap),
                        2*(prop.rx+gap),2*(prop.ry+gap),boxstyle=f'round,pad=0,rounding_size={gap}',
                        facecolor=shade,edgecolor='none')
                ax.add_patch(shape)
        ax.axhline(0,lw=1,ls=':',color='#B0BCC6',zorder=0)
        for arm,c,width in [('P_B',navy,1.3),('C',color,2.7)]:
            x,y,_ = np.asarray(row['arms'][arm]['path']).T
            if arm=='P_B':
                ax.plot(x,y,color=c,ls='--',linewidth=width)
                ax.scatter(x[-1],y[-1],s=68,color=c,marker='x',linewidth=2,zorder=6)
            else:
                ax.plot(x,y,color=c,linewidth=width)
                ax.scatter(x[-1],y[-1],s=45,color=c,zorder=7)
        ax.scatter(0,0,s=48,facecolor='white',edgecolor=navy,linewidth=1.8,zorder=8)
        ax.scatter(6,0,s=240,marker='*',facecolor='none',edgecolor=navy,linewidth=1.5,zorder=8)
        ax.set(xlim=(-.5,6.5),ylim=(-2,2.15),xticks=range(7),yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=gray,pad=6)
        ax.text(-.29,-1.68,f"Scene {row['index']:03d}",size=9,color=gray)
    fig.text(.035,.10,'Distances in body lengths    /    Circle = start    /    Star = goal    /    Gray halo = 0.5 L body clearance    /    Cross = P-B endpoint',color=gray,size=10)
    fig.savefig(OUT/'routes/comparison.png',dpi=132)
    plt.close(fig)


def measures(row):
    s = row['one']
    h = row['horizon']
    d = dict(one=s['xy'],four=h['4']['xy'],eight=h['8']['xy'],sixteen=h['16']['xy'],
             rotation=s['deg'],contact_recall=s['contact']['recall'],edge_recall=s['edge']['recall'],
             first=row['slices']['no_prior_block']['contact']['recall'],
             first_precision=row['slices']['no_prior_block']['contact']['precision'],
             after_free=row['slices']['previous_free']['contact']['recall'],
             six=row['directions']['accuracy'],nine=row['branches']['accuracy'],
             mixed=row['mixed_all_correct'],wrong_xy=row['wrong_command']['xy'])
    if 'latent' in row:
        d.update(copy_gain=row['latent']['improvement'],wrong_rise=row['latent']['shuffle_rise'])
    if 'paired_latent' in row:
        d.update(paired_rise=row['paired_latent']['shuffle_rise'])
    return d


def summary():
    models,logs = {},{}
    for arm in ['C_72001','C_72002','A_72001','B_72001','D_72001','E_72001','E_72002']:
        prefix = OUT/'models'/arm
        models[arm] = measures(load(prefix.with_suffix('.json')))
        lines = [json.loads(x) for x in prefix.with_suffix('.jsonl').read_text().splitlines()]
        logs[arm] = [dict(completed=max(r['step'] for r in lines if r['stage']==stage),
                          selected=max(r['step'] for r in lines if r['stage']==stage and r['saved']))
                    for stage in [1,2,3]]
    mean = {}
    for arm in ('C','E'):
        group = [v for k,v in models.items() if k.startswith(arm+'_')]
        mean[arm] = {k:sum(v[k] for v in group)/len(group) for k in group[0]}
    routes = load(OUT/'routes/scores.json')
    gates = {}
    for name,v in [('C_72001',models['C_72001']),('C_72002',models['C_72002']),('C_mean',mean['C'])]:
        gates[name] = dict(four=v['four']<=.06,eight=v['eight']<=.15,first=v['first']>=.85,
                           six=v['six']>=.95,copy=v['copy_gain']>=.30,shuffle=v['wrong_rise']>=.20)
    for arm in ('C','E'):
        with (OUT/f'models/{arm}_72001.pt').open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==routes['stamps'][arm]
    for k in ('C','C_guard','E','E_guard'):
        gates[k+'_arrivals'] = routes['overall'][k]['safe_arrivals']>=140
    used = sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file())
    assert used<5*2**30
    out = dict(primary='C_72001',models=models,mean=mean,training=logs,
               routes=routes['overall'],coverage=load(OUT/'registration.json'),
               gates=gates,bytes_before_report=used)
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps({'mean':mean,'gates':gates,'MiB':used/2**20},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure-only',action='store_true')
    args = parser.parse_args()
    trajectory_figure()
    if not args.figure_only:
        summary()
