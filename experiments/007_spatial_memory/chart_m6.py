"""Visual comparison of M6 stabilization on archived and new camera-matched routes."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .chart_k import BLUE, DIM, INK, RULE, SOFT, TEAL, WHITE, font
    from .score_m6 import OUT
else:
    from chart_k import BLUE, DIM, INK, RULE, SOFT, TEAL, WHITE, font
    from score_m6 import OUT


NAMES = dict(A='M0 帧间跟踪',W='多点匹配，立即切换',B='渐进启停，匹配中断后回到 A',
             C='匹配中断后保留屏幕偏移',D='两帧确认，保留相对变换并渐进修正')
ROUTES = dict(r4='半径 4 L',r6='半径 6 L',r8='半径 8 L',
              free_visible='不限半径 · 整身在画内',free='不限半径 · 允许出画')
RED = '#A93933'
PINK = '#FFF2EE'
PALE = '#F4F7FB'


def chart(s,independent):
    cases = [(key,s[key]['main']) for key in ROUTES]
    matched = s['paired']
    long = s['long']['main']
    image = Image.new('RGB',(2000,1920),WHITE)
    d = ImageDraw.Draw(image)

    def text(x,y,label,size=23,color=INK,bold=False,anchor='lm'):
        d.text((x,y),label,fill=color,font=font(size,bold),anchor=anchor)

    def cell(x,y,label,size=23,color=INK,bold=False):
        text(x,y,label,size,color,bold,'mm')

    def rule(y):
        d.line((48,y,1952,y),RULE,2)

    def strip(y,fill):
        d.rounded_rectangle((42,y-25,1958,y+25),9,fill=fill)

    def interval(effect):
        lo,hi = effect['ci95']
        return f"{effect['delta']:+.2f} px   [{lo:+.2f}, {hi:+.2f}]"

    text(55,56,'007M6    /    多点匹配时断时续，怎样减少宠物的位置突跳？',40,INK,True)
    text(1944,56,'仅仿真    ·    冻结权重    ·    640 × 360',23,DIM,False,'rm')
    text(55,114,'只选出生点全程在画内的轨迹。D 用连续两帧确认匹配，逐步修正位置。匹配中断时，继续用上次确认的首帧对齐关系。',25,DIM)
    rule(155)

    text(55,200,f"原始长片    /    {long['clips']} 条，{long['steps']:,} 步",29,INK,True)
    text(1944,200,'从 W 到 D    ·    同一组长片，含静止和移动',22,DIM,False,'rm')
    w,direct = long['W'],long['D']
    metrics = [
        ('平均位置误差',f"{w['mean']:.2f} → {direct['mean']:.2f} px",
         f"下降 {1-direct['mean']/w['mean']:.1%}"),
        ('平均步误差',f"{w['step_px']:.3f} → {direct['step_px']:.3f} px",
         f"下降 {1-direct['step_px']/w['step_px']:.1%}"),
        ('突跳次数',f"{w['jumps']} → {direct['jumps']} 次",'单步误差超过 20 px')]
    for j,(title,value,note) in enumerate(metrics):
        x = 48+642*j
        d.rounded_rectangle((x,238,x+620,365),12,SOFT)
        text(x+25,272,title,23,TEAL,True)
        text(x+595,272,note,22,TEAL,False,'rm')
        text(x+24,325,value,36,INK,True)
    text(55,416,'方案与匹配策略',22,DIM,True)
    heads = [(690,'位置均值 px'),(898,'位置 P95 px'),(1082,'步均值 px'),
             (1267,'步 P95 px'),(1451,'最大步误差 px'),(1628,'> 5 px'),(1755,'> 10 px'),(1887,'> 20 px')]
    for x,head in heads:
        cell(x,416,head,21,DIM,True)
    scale = max(long[a]['mean'] for a in NAMES)
    for j,(arm,label) in enumerate(NAMES.items()):
        y = 472+55*j
        r = long[arm]
        if arm in 'WD':
            strip(y,SOFT if arm=='D' else PINK)
        color = TEAL if arm=='D' else RED if arm=='W' else BLUE
        text(55,y,arm,25,color,True)
        text(113,y,label,23,INK,arm=='D')
        d.rounded_rectangle((565,y-6,706,y+6),6,RULE)
        d.rounded_rectangle((565,y-6,565+round(141*r['mean']/scale),y+6),6,color)
        nums = [f"{r['mean']:.2f}",f"{r['p95']:.2f}",f"{r['step_px']:.3f}",
                f"{r['step_p95']:.2f}",f"{r['max_step']:.2f}",
                str(r['jumps5']),str(r['jumps10']),str(r['jumps'])]
        for i,((x,_),val) in enumerate(zip(heads,nums,strict=True)):
            ink = color if arm=='D' or (arm=='W' and i==7) else INK
            cell(764 if i==0 else x,y,val,24,ink,arm=='D' or i==7)
    ci = long['contrasts']
    text(55,757,'长片位置均值差及配对 95% 置信区间',22,DIM)
    text(652,757,'D − W     '+interval(ci['D-W']),23,TEAL,True)
    text(1370,757,'D − A     '+interval(ci['D-A']),23,INK,True)
    rule(801)

    text(55,850,'新路线    /    沿桌面往返，比较移动范围',29,INK,True)
    text(1944,850,'每 15 秒完成一轮    ·    L 表示宠物身长',22,DIM,False,'rm')
    def table(y0,cases):
        text(55,y0,'路线条件',22,DIM,True)
        cell(374,y0,'条数',22,DIM,True)
        groups = [(638,'平均位置误差 px'),(1053,'突跳次数'),(1590,'D 的其他指标')]
        for x,name in groups:
            cell(x,y0,name,22,DIM,True)
        xcols = (503,638,773,943,1053,1163,1338,1500,1662,1850)
        labels = ('A','W','D','A','W','D','P95 px','步均值 px','≤ 0.5 L','平均误差 L')
        for x,label in zip(xcols,labels,strict=True):
            cell(x,y0+44,label,21,TEAL if label=='D' else DIM,True)
        for j,(key,r) in enumerate(cases):
            y = y0+95+j*55
            if j%2==0:
                strip(y,PALE)
            text(55,y,ROUTES[key],23,INK,j==len(cases)-1)
            cell(374,y,str(r['clips']),23,DIM)
            nums = ([f"{r[a]['mean']:.2f}" for a in 'AWD'] + [str(r[a]['jumps']) for a in 'AWD']
                    + [f"{r['D']['p95']:.2f}",f"{r['D']['step_px']:.3f}",f"{r['D']['half_l']:.1%}",
                       f"{r['D']['mean_l']:.3f}"])
            for i,(x,val) in enumerate(zip(xcols,nums,strict=True)):
                color = TEAL if i in (2,5) else RED if i==4 and r['W']['jumps'] else INK
                cell(x,y,val,24,color,i in (2,5))
        for x in (434,859,1235):
            d.line((x,y0-18,x,y0+65+len(cases)*55),RULE,2)
    table(905,cases)
    rule(1267)
    text(55,1305,f"五组均复用相同的 {len(matched['ids'])} 段相机录像和出生点。路线方向和速度可能不同。半身长内比例按桌面实际落点偏差计算。",22,DIM)
    text(55,1350,'固定半径组全程留在画内。不限半径组在可行范围内尽量走远，允许出画组也统计画面外的定位误差。',22,DIM)
    text(55,1395,'步误差为相邻帧预测位移和真实位移之差的长度。三个阈值分别累计超过该值的步数。',22,DIM)
    rule(1432)
    text(55,1476,'独立复核    /    更换桌面和相机轨迹后，平均精度的改善没有稳定复现',28,INK,True)
    text(1944,1476,'全新仿真    ·    每组 6 条，6,300 步',22,DIM,False,'rm')
    table(1532,[(key,independent[key]['main']) for key in independent['splits']])
    rule(1840)
    text(55,1880,'四组 D 相对 A 的平均误差差值，配对 95% 置信区间均包含零。匹配长期失效时，纠偏无法消除底层跟踪的漂移。',22,RED,True)
    text(1944,1880,'FAMILIAR    /    007-M6',19,DIM,True,'rm')
    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,default=OUT/'scores.json')
    parser.add_argument('--independent',type=Path,default=OUT/'independent_scores.json')
    parser.add_argument('--output',type=Path,default=OUT/'summary.png')
    args = parser.parse_args()
    chart(json.loads(args.scores.read_text(encoding='utf-8')),
          json.loads(args.independent.read_text(encoding='utf-8'))).save(args.output)
