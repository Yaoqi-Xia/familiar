"""Build the 007-L frozen perspective comparison from the scored JSON."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .chart_k import BLUE, DIM, INK, RULE, SOFT, TEAL, WHITE, font
    from .score_l import OUT
else:
    from chart_k import BLUE, DIM, INK, RULE, SOFT, TEAL, WHITE, font
    from score_l import OUT


NAMES = dict(P0="H3 固定换算", P1="H3 共享身长", P2="仿真首帧真值",
             P3="MoGe-2 桌面拟合", P4="GeoCalib 标定")
AMBER = "#895019"


def chart(scores):
    arms = scores['arms']
    n = len(arms)
    data = scores['test']
    image = Image.new('RGB',(1800,945+57*n),WHITE)
    d = ImageDraw.Draw(image)

    def text(x,y,s,size=24,fill=INK,bold=False,anchor='lm'):
        d.text((x,y),s,font=font(size,bold),fill=fill,anchor=anchor)

    def row(y):
        d.line((52,y,1748,y),RULE,2)

    def cell(x,y,s,**kw):
        text(x,y,s,anchor='mm',**kw)

    def arm_name(a,x,y):
        color = AMBER if a=='P2' else BLUE
        text(x,y,a,24,color,True)
        text(x+64,y,NAMES[a],23,color if a=='P2' else INK,a=='P1')

    text(52,59,'007L   /   按身长移动时，首帧透视有多重要？',42,INK,True)
    text(1748,59,'固定权重    ·    单目 RGB    ·    640 × 360',23,DIM,anchor='rm')
    text(52,120,'所有方案使用相同的身长指令和虚拟目标。目标的 1 L 在首帧中心等效为 24 px。',25,DIM)
    text(1748,120,'P2 用仿真真值替换首帧投影，仅供诊断。',22,AMBER,anchor='rm')
    row(162)
    text(52,206,f'原测试集    /    {data["P1"]["clips"]} 条短片，{data["P1"]["steps"]:,} 步',27,INK,True)
    text(1748,206,'误差越小越好，关闭神经纠偏的结果单列。',22,DIM,anchor='rm')
    text(52,263,'透视来源',22,DIM,True)
    headings = [('均值 px',420),('P95 px',602),('均值 L',766),('出生点出画 px',969),
                ('同终点分散 px',1207),('直径误差',1440),('关闭纠偏 px',1646)]
    for title,x in headings:
        cell(x,263,title,size=22,fill=DIM,bold=True)
    for i,a in enumerate(arms):
        y = 320+57*i
        if a=='P1':
            d.rounded_rectangle((42,y-25,1758,y+25),radius=8,fill=SOFT)
        if a=='P2':
            d.rounded_rectangle((42,y-25,1758,y+25),radius=8,fill='#FFF5E6')
        arm_name(a,52,y)
        r=data[a]
        values = (f"{r['mean']:.2f}",f"{r['p95']:.2f}",f"{r['mean_l']:.3f}",
                  f"{r['exit']:.2f}",f"{r['matched']:.2f}",f"{100*r['size_mape']:.2f}%",
                  f"{scores['raw']['test'][a]['mean']:.2f}")
        for j,((_,x),s) in enumerate(zip(headings,values,strict=True)):
            cell(x,y,s,size=25,bold=j==0,fill=TEAL if (j==0 and a=='P1') else INK)

    top = 320+57*n
    row(top)
    text(52,top+54,'相对 P1 的误差变化',29,INK,True)
    text(52,top+101,'原测试集均值差与 95% 置信区间，负值表示改善。',21,DIM)
    text(960,top+54,'其他场景的平均误差',29,INK,True)
    text(960,top+101,'单位为像素。长片覆盖 30、60 和 120 秒。',21,DIM)
    d.line((924,top+38,924,top+426),RULE,2)
    pairs = {}
    for arm in arms:
        if arm=='P1':
            continue
        key = 'P1-P0' if arm=='P0' else arm+'-P1'
        effect = scores['contrasts']['test'][key]
        delta = effect['delta']
        lo,hi = effect['ci95']
        pairs[arm] = (-delta,-hi,-lo) if arm=='P0' else (delta,lo,hi)
    lo = min([0]+[v[1] for v in pairs.values()])
    hi = max([1e-6]+[v[2] for v in pairs.values()])

    def col(value):
        return int(190+370*(value-lo)/(hi-lo))

    for value in dict.fromkeys([lo,0,hi]):
        x=col(value)
        d.line((x,top+183,x,top+410),INK if value==0 else RULE,2)
        if value==0 or abs(x-col(0))>65:
            cell(x,top+151,f'{value:+.1f}' if value else '0',size=19,fill=DIM)
    text(880,top+151,'差值   [下限, 上限]',20,DIM,anchor='rm')
    for i,(a,(delta,l,u)) in enumerate(pairs.items()):
        y=top+208+i*55
        color = AMBER if a=='P2' else TEAL if u<0 else BLUE
        text(52,y,a+' − P1',23,color,True)
        d.line((col(l),y,col(u),y),color,3)
        for bound in (l,u):
            d.line((col(bound),y-7,col(bound),y+7),color,3)
        d.ellipse((col(delta)-7,y-7,col(delta)+7,y+7),fill=color)
        text(880,y,f'{delta:+.2f}   [{l:+.2f}, {u:+.2f}]',21,INK,anchor='rm')
    groups = [('fresh','J 追加集'),('unseen','偏心出生'),('long','H 长片')]
    text(960,top+151,'方案',22,DIM,True)
    for j,(split,name) in enumerate(groups):
        cell(1280+j*186,top+151,name,size=22,fill=DIM,bold=True)
    for i,a in enumerate(arms):
        y=top+203+i*50
        arm_name(a,960,y)
        for j,(split,name) in enumerate(groups):
            label = f"{scores[split][a]['mean']:.2f}" if split in scores else '—'
            cell(1280+j*186,y,label,size=23)
    row(top+455)
    text(52,top+501,'P0 沿用旧换算。P3 和 P4 沿用 H3 的桌面方向。同终点分散使用调整过的起点。',22,DIM)
    if 'P4' in data:
        p = data['P4']
        text(1748,top+501,f"P4 有 {p['fallback_clips']} 条整段回退至 P1，另有 {p['invalid_steps']} 步回退。",22,AMBER,anchor='rm')
    text(52,top+553,f"按相机轨迹聚类重采样 {scores['resamples']:,} 次。置信区间反映场景抽样差异。",22,DIM)
    text(1748,top+553,'仿真回放    /    未验证实机迁移',22,DIM,anchor='rm')
    return image


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,default=OUT/'scores.json')
    p.add_argument('--output',type=Path,default=OUT/'results.png')
    args = p.parse_args()
    chart(json.loads(args.scores.read_text(encoding='utf-8'))).save(args.output)
