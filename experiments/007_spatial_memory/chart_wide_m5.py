"""Show the post-hoc W comparison using only the archived 007-M5 wide report."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .chart_k import BLUE, DIM, INK, RULE, TEAL, WHITE, font
else:
    from chart_k import BLUE, DIM, INK, RULE, TEAL, WHITE, font


OUT = Path(__file__).resolve().parents[2]/'runs'/'007_spatial_memory'/'view_m5'
RED = '#AA352F'
PALE = '#F5F8FC'
AMBER = '#8C4C12'


def chart(report):
    if not (report['exploratory'] and report['studied_after_main']):
        raise ValueError('Expected the exploratory 007-M5 protocol')
    cases = [('原测试短片',report['test']['main']),('短程组',report['test']['product']),
             ('追加短片',report['fresh']['main']),('长片',report['long']['main'])]
    long = cases[-1][1]
    arms = ('A','G','W')
    image = Image.new('RGB',(1880,1364),WHITE)
    d = ImageDraw.Draw(image)

    def text(x,y,s,size=23,color=INK,bold=False,anchor='lm'):
        d.text((x,y),s,fill=color,font=font(size,bold),anchor=anchor)

    def cell(x,y,s,size=23,color=INK,bold=False):
        text(x,y,s,size,color,bold,'mm')

    def rule(y):
        d.line((48,y,1832,y),RULE,2)

    text(52,57,'007M5    /    放宽多点匹配后，平均定位误差下降，突跳增多',40,INK,True)
    text(1828,57,'补充实验    ·    仅仿真    ·    640 × 360',22,DIM,False,'rm')
    text(52,115,'A 为原始帧间跟踪，G 为严格多点匹配。W 在查看主实验结果后新增，去掉 G 中两项相对 A 的 9 px 距离限制，其余不变。',23,DIM)
    rule(154)
    text(52,202,f"长片    /    {long['clips']} 条，{long['steps']:,} 步",28,INK,True)
    text(1828,202,'从 G 到 W    ·    出生点全程在画内',22,DIM,False,'rm')
    before,after = long['G'],long['W']
    gain = 1-after['mean']/before['mean']
    ratio = after['step_px']/before['step_px']
    highlight = [
        ('平均位置误差', f"{before['mean']:.2f} → {after['mean']:.2f} px",
         f"下降 {gain:.1%}",TEAL,'#E8F5F2'),
        ('平均步误差', f"{before['step_px']:.3f} → {after['step_px']:.3f} px",
         f"达到原来的 {ratio:.2f} 倍",RED,'#FFF3EF'),
        ('突跳次数', f"{before['jumps']} → {after['jumps']} 次",
         f"每千步 {1000*after['jumps']/long['steps']:.2f} 次",RED,'#FFF3EF')]
    for j,(title,value,change,color,fill) in enumerate(highlight):
        x = 48+j*602
        d.rounded_rectangle((x,243,x+579,380),12,fill)
        text(x+28,279,title,23,color,True)
        text(x+550,279,change,22,color,True,'rm')
        text(x+27,339,value,38,INK,True)

    transitions = long['transitions']
    enter,leave = [transitions[k]['jumps'] for k in ('enter','leave')]
    total = after['jumps']
    if enter+leave!=total:
        raise ValueError('Inspect jump counts before updating the transition caption')
    text(52,428,f"W 的 {total} 次突跳全部发生在切换匹配状态的那一帧。",26,RED,True)
    text(766,428,f"开始采用匹配时 {enter} 次，停止采用时 {leave} 次。",24,INK)
    text(1828,428,f"涉及 {long['jump_clips']} / {long['clips']} 条长片",24,DIM,True,'rm')
    rule(464)
    text(52,511,'四组轨迹逐项对照',28,INK,True)
    text(1828,511,'条形从零开始，同一列共用刻度。突跳率按每千步计算。',22,DIM,False,'rm')
    text(52,567,'轨迹组',22,DIM,True)
    cell(299,567,'方案',22,DIM,True)
    columns = [('mean',363,282,739,'位置均值 px','.3f'),
               ('step_px',793,217,1100,'步误差 px','.3f'),
               ('jumps',1150,155,1379,'突跳次数',',d')]
    maxima = {}
    for key,left,width,right,label,fmt in columns:
        cell((left+right)//2,567,label,22,DIM,True)
        maxima[key] = max(data[a][key] for _,data in cases for a in arms)
    cell(1480,567,'每千步',21,DIM,True)
    cell(1699,567,'W − G 位置均值差',21,DIM,True)
    for i,(name,data) in enumerate(cases):
        y = 673+i*154
        if i%2:
            d.rounded_rectangle((40,y-72,1840,y+72),9,fill=PALE)
        text(52,y-30,name,25,INK,True)
        text(52,y+10,f"{data['clips']} 条",21,DIM)
        text(52,y+43,f"{data['steps']:,} 步",21,DIM)
        for j,a in enumerate(arms):
            cy = y+(j-1)*46
            tag_color = dict(A=DIM,G=BLUE,W=INK)[a]
            cell(299,cy,a,25,tag_color,True)
            for key,left,width,right,_,fmt in columns:
                color = tag_color if a!='W' else TEAL if key=='mean' else RED
                value = data[a][key]
                length = round(width*value/maxima[key]) if maxima[key] else 0
                d.rounded_rectangle((left,cy-6,left+width,cy+6),6,fill=RULE)
                if length:
                    d.rounded_rectangle((left,cy-6,left+length,cy+6),min(6,length//2),fill=color)
                text(right,cy,format(value,fmt),24,color,a=='W','rm')
            cell(1480,cy,f"{data[a]['jumps']*1000/data['steps']:.2f}",22,
                 RED if a=='W' else tag_color,a=='W')
        effect = data['W-G']
        low,high = effect['ci95']
        cell(1699,y-21,f"{effect['delta']:+.3f} px",26,TEAL,True)
        cell(1699,y+22,f"[{low:+.3f}, {high:+.3f}]",20,DIM)
    rule(1225)
    text(52,1255,'所有组均要求出生点全程在画内。短程组取自原测试短片，另要求目标全程在画内，离出生点最远不超过 4 个身长。',21,DIM)
    text(52,1293,'步误差为相邻帧预测位移和真实位移之差的长度，超过 20 px 计一次突跳。方括号给出按场景配对的 95% 置信区间。',21,DIM)
    text(52,1331,'W 为探索性对照，置信区间未校正事后选取方案的影响。',20,AMBER,True)
    text(1828,1331,'FAMILIAR    /    007-M5',19,DIM,True,'rm')
    return image


if __name__ == '__main__':
    data = json.loads((OUT/'wide.json').read_text(encoding='utf-8'))
    chart(data).save(OUT/'wide.png')
