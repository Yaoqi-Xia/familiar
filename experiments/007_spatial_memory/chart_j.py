"""Render the primary and independent 007-J results from the locked paired scores."""
import json
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
if __package__:
    from .score_j import OUT
else:
    from score_j import OUT


INK='#152C40'
DIM='#4E6376'
BLUE='#245FBA'
TEAL='#00796B'
PAPER='#FFFFFF'
RULE='#D9E3EC'


@lru_cache(None)
def face(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size)


def chart(scores):
    image=Image.new('RGB',(1540,1030),PAPER)
    draw=ImageDraw.Draw(image)

    def label(x,y,s,size=23,ink=INK,bold=False,at='lm'):
        draw.text((x,y),str(s),font=face(size,bold),anchor=at,fill=ink)

    label(52,59,'007J   /   看见逻辑球体，定位改善了多少？',39,INK,True)
    label(1488,60,'主方案 C    ·    单训练种子    ·    640 × 360',23,DIM,False,'rm')
    label(52,121,'短序列平均落脚点误差及配对差异，单位为原始画面像素。所有预测均计入。',24,DIM)
    draw.line((52,166,1488,166),fill=RULE,width=2)
    cols=[('方案',56),('原测试集',538),('新场景',771),('原测试 P95',1007),('出生点出画',1238),('静止 120 秒',1477)]
    for i,(name,x) in enumerate(cols):
        label(x,211,name,24,INK,True,'rm' if i else 'lm')
    names=[('H3','原模型'),('A','干净 RGB 微调'),('B','固定直径球体'),('C','透视球体'),('D','透视球体 + Body Token')]
    for i,(arm,name) in enumerate(names):
        y=263+i*61
        color={'C':BLUE,'D':TEAL}.get(arm,INK)
        if arm in ('C','D'):
            draw.rounded_rectangle((42,y-26,1498,y+27),radius=8,
                                   fill='#EDF4FF' if arm=='C' else '#E9F7F3')
        label(56,y,arm,25,color,True)
        label(136,y,name,24,color)
        a=scores['test'][arm]
        numbers=[a['mean'],scores['fresh'][arm]['mean'],a['p95'],a['exit'],
                 scores['long'][arm]['seconds']['120']['sleep_end']]
        for (_,x),v in zip(cols[1:],numbers):
            label(x,y,f'{v:.2f}',25,color,arm in ('C','D'),'rm')
    draw.line((52,554,1488,554),fill=RULE,width=2)
    label(52,605,'平均误差变化与 95% 置信区间',29,INK,True)
    label(1488,605,'负值代表误差下降    ·    竖线代表无变化',22,DIM,False,'rm')
    reports=[(split,k,scores['contrasts'][split][k]) for k in ('C-A','D-C') for split in ('test','fresh')]
    bound=max(.5,max(abs(v) for _,_,r in reports for v in r['ci95']))
    limit=((int(bound*4)+1)/4)
    left,right=490,1080
    def pixel(val):
        return round((left+right)/2+val*(right-left)/(2*limit))
    for n in (-1,-.5,0.,.5,1):
        x=pixel(n*limit)
        draw.line((x,684,x,920),fill=INK if n==0 else RULE,width=2 if n==0 else 1)
        label(x,661,f'{n*limit:+.2f}' if n else '0',20,DIM,False,'mm')
    label(1484,661,'差值   [下限, 上限]',21,DIM,False,'rm')
    for i,(split,k,r) in enumerate(reports):
        color=BLUE if k=='C-A' else TEAL
        y=710+i*60
        label(56,y,'画球  C − A' if k=='C-A' else '加 Token  D − C',23,color,True)
        label(415,y,'原测试集' if split=='test' else '新场景',22,DIM,False,'rm')
        lo,hi=r['ci95']
        draw.line((pixel(lo),y,pixel(hi),y),fill=color,width=4)
        for val in (lo,hi):
            x=pixel(val)
            draw.line((x,y-9,x,y+9),fill=color,width=3)
        x=pixel(r['delta'])
        draw.ellipse((x-9,y-9,x+9,y+9),fill=color)
        label(1484,y,f"{r['delta']:+.3f}    [{lo:+.3f}, {hi:+.3f}]",23,INK,False,'rm')
    draw.line((52,941,1488,941),fill=RULE,width=2)
    label(52,982,'原测试 256 条，新场景 128 条。按相机轨迹聚类重采样 10,000 次。静止列使用另 6 条两分钟轨迹的终点。',22,DIM)
    return image


if __name__=='__main__':
    scores=json.loads((OUT/'eval'/'scores.json').read_text())
    chart(scores).save(OUT/'results.png')
