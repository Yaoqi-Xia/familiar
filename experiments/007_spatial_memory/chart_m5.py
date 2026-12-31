"""Draw a single 007-M5 comparison from the exported score report."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .chart_k import BLUE, DIM, INK, RULE, SOFT, TEAL, WHITE, font
    from .score_m5 import OUT
else:
    from chart_k import BLUE, DIM, INK, RULE, SOFT, TEAL, WHITE, font
    from score_m5 import OUT


NAMES = dict(A='M0 · 帧间跟踪 + 首帧透视', B='帧间跟踪 + 逐帧透视',
             C='融合 A 与 B，限制修正幅度', D='单点直跟出生点 + 逐帧透视',
             F='多点直跟出生点 + 逐帧透视', G='多点对齐桌面 + 首帧透视',
             E='估计出生点 + 真实透视与尺度', H='真实出生点 + 逐帧估计透视')
AMBER = '#8C4C12'
SAND = '#FFF5E6'
PALE = '#F5F8FC'
ALERT = '#AE3535'


def chart(report):
    primary = report['test']['main']
    groups = [('短程组',report['test']['product']),('追加短片',report['fresh']['main']),
              ('长片',report['long']['main'])]
    offline = set(report['offline_only'])
    live = [a for a in NAMES if a not in offline]
    image = Image.new('RGB',(2000,1522),WHITE)
    d = ImageDraw.Draw(image)

    def text(x,y,s,size=23,color=INK,bold=False,align='lm'):
        d.text((x,y),s,fill=color,font=font(size,bold),anchor=align)

    def cell(x,y,s,size=23,color=INK,bold=False):
        text(x,y,s,size,color,bold,'mm')

    def line(y):
        d.line((48,y,1952,y),RULE,2)

    def tag(a,x,y):
        color = AMBER if a in offline else TEAL if a=='A' else BLUE
        cell(x,y,a,25,color,True)

    def highlight(y,height,color):
        d.rounded_rectangle((40,y-height,1960,y+height),radius=8,fill=color)

    def minimum(group,key):
        return min((group[a][key] for a in live if group[a][key] is not None),default=None)

    text(54,57,'007M5    /    出生点一直在画内，怎样让宠物站得更稳？',41,INK,True)
    text(1946,57,'仿真回放    ·    冻结权重    ·    640 × 360',23,DIM,align='rm')
    text(54,116,'主组按整段轨迹筛选，只要求出生点的投影始终在画面内。跟踪失败、遮挡和回退时的误差全部计入。',24,DIM)
    line(154)

    text(54,201,f"原测试集    /    {primary['clips']} 条入组，共 {report['test']['all']['clips']} 条短片",29,INK,True)
    text(1946,201,f"共 {primary['steps']:,} 步    ·    绿色粗体标出无需真值的方案中各列最佳值",22,TEAL,align='rm')
    text(54,259,'方案与参考方式',22,DIM,True)
    columns = [(683,'平均位置误差 px'),(964,'位置 P95 px'),(1140,'平均误差 L'),
               (1315,'误差 ≤ 0.5 L'),(1493,'步误差 px'),(1679,'步 P95 px'),(1865,'突跳次数')]
    keys = ('mean','p95','mean_l','half_l','step_px','step_p95','jumps')
    formats = ('.3f','.2f','.3f','.1%','.3f','.2f',',d')
    for x,title in columns:
        cell(x,259,title,22,DIM,True)
    best = {key:minimum(primary,key) for key in keys}
    best['half_l'] = max(primary[a]['half_l'] for a in live)
    denominator = max(max(primary[a]['mean'] for a in NAMES),.0001)
    for j,a in enumerate(NAMES):
        y = 316+54*j+(36 if a in offline else 0)
        if a in offline:
            highlight(y,25,SAND)
        elif j%2==0:
            highlight(y,25,PALE)
        tag(a,70,y)
        text(114,y,NAMES[a],24,AMBER if a in offline else INK,a=='A')
        bar = round(236*primary[a]['mean']/denominator)
        d.rounded_rectangle((516,y-6,752,y+6),6,fill=RULE)
        if bar:
            color = AMBER if a in offline else TEAL if primary[a]['mean']==best['mean'] else BLUE
            d.rounded_rectangle((516,y-6,516+bar,y+6),min(6,bar//2),fill=color)
        for i,((x,_),key,fmt) in enumerate(zip(columns,keys,formats,strict=True)):
            value = primary[a][key]
            win = a in live and value==best[key]
            color = AMBER if a in offline else TEAL if win else INK
            if key=='jumps' and value>primary['A']['jumps'] and a in live:
                color = ALERT
            cell(822 if i==0 else x,y,format(value,fmt),25,color,win)
    text(54,630,'离线诊断    /    E、H 分别用仿真真值替换画面投影和出生点，用于分辨误差来源。',21,AMBER,True)
    line(773)

    text(54,821,'相对 A 的平均位置误差变化',28,INK,True)
    text(54,866,'原测试集主组，单位为像素。负值表示改善。',22,DIM)
    text(951,821,'短程组和其他场景的表现',28,INK,True)
    text(951,866,'每组依次列出平均位置误差、位置 P95 和平均步误差，单位均为像素。',21,DIM)
    d.line((910,803,910,1371),RULE,2)
    effects = {a:primary['contrasts'][a+'-A'] for a in NAMES if a!='A'}
    low = min(-.01,min(e['ci95'][0] for e in effects.values()))
    high = max(.01,max(e['ci95'][1] for e in effects.values()))

    def sx(value):
        return round(148+372*(value-low)/(high-low))

    centers = (1152,1472,1792)
    for x,(name,group) in zip(centers,groups,strict=True):
        cell(x,920,f"{name}  ·  {group['clips']} 条",23,INK,True)
        for offset,title in zip((-100,0,100),('均值','P95','步误差'),strict=True):
            cell(x+offset,965,title,20,DIM,True)
    cell(334,920,'←  改善                        恶化  →',20,DIM)
    cell(710,965,'均值差与 95% 置信区间',20,DIM,True)
    for val in (low,0.,high):
        if not val or abs(sx(val)-sx(0))>66:
            cell(sx(val),965,f'{val:+.1f}' if val else '0',19,DIM)
    ys = [1010+47*i for i in range(len(NAMES))]
    for j,(a,y) in enumerate(zip(NAMES,ys,strict=True)):
        if a in offline:
            highlight(y,22,SAND)
        elif a=='A':
            highlight(y,22,SOFT)
        elif j%2==0:
            highlight(y,22,PALE)
    for val in (low,high,0.):
        d.line((sx(val),988,sx(val),1363),DIM if not val else RULE,2)
    for x in (1312,1632):
        d.line((x,903,x,1364),RULE,2)
    for a,y in zip(NAMES,ys,strict=True):
        tag(a,70,y)
        tag(a,966,y)
        if a=='A':
            cell(710,y,'基线',22,TEAL,True)
            d.ellipse((sx(0)-6,y-6,sx(0)+6,y+6),fill=TEAL)
        else:
            delta = effects[a]['delta']
            lo,hi = effects[a]['ci95']
            color = AMBER if a in offline else TEAL if hi<0 else ALERT if lo>0 else BLUE
            x = sx(delta)
            d.line((sx(lo),y,sx(hi),y),color,4)
            for bound in (lo,hi):
                d.line((sx(bound),y-7,sx(bound),y+7),color,3)
            d.ellipse((x-7,y-7,x+7,y+7),fill=color)
            cell(710,y,f'{delta:+.3f}   [{lo:+.3f}, {hi:+.3f}]',22,AMBER if a in offline else INK)
        for x,(_,group) in zip(centers,groups,strict=True):
            for off,key in zip((-100,0,100),('mean','p95','step_px'),strict=True):
                value = group[a][key]
                win = a in live and value is not None and value==minimum(group,key)
                color = AMBER if a in offline else TEAL if win else INK
                fmt = '.3f' if key=='mean' else '.2f'
                cell(x+off,y,'—' if value is None else format(value,fmt),23,color,win)
    line(1381)
    text(54,1415,'短程组取自原测试集主组，另要求目标始终在画内，离出生点最远不超过 4 个身长。追加短片和长片沿用主组条件。',22,DIM)
    text(54,1457,'L 表示宠物身长。步误差衡量相邻帧的预测位移与真实位移相差多少，超过 20 px 计为一次突跳。',22,DIM)
    text(54,1497,f"按 {primary['clusters']} 个相机场景配对重采样 {report['resamples']:,} 次。区间反映场景抽样差异。",21,DIM)
    text(1946,1497,'FAMILIAR    /    007-M5',19,DIM,True,'rm')
    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,default=OUT/'scores.json')
    parser.add_argument('--output',type=Path,default=OUT/'summary.png')
    args = parser.parse_args()
    chart(json.loads(args.scores.read_text(encoding='utf-8'))).save(args.output)
