"""007-M. Show position error alongside continuity and reference controls."""
import json
from PIL import Image, ImageDraw

if __package__:
    from .chart_k import BLUE,DIM,INK,RULE,SOFT,TEAL,WHITE,font
    from .score_m import OUT
else:
    from chart_k import BLUE,DIM,INK,RULE,SOFT,TEAL,WHITE,font
    from score_m import OUT

NAMES = dict(M0='基础投影',B='首帧 · 原始 E3',C='首帧 · 严格',R='近帧 · 严格',
             D='双参考 · 严格',O='真值选取参考点')
TAGS = dict(M0='M0',B='M2-B',C='M2-C',R='M3-B',D='M3-C',O='诊断')
AMBER = '#88490C'
RED = '#AD3632'


def chart(s,diagnostic):
    image = Image.new('RGB',(1740,1240),WHITE)
    d = ImageDraw.Draw(image)
    def text(x,y,content,size=23,color=INK,bold=False,align='lm'):
        d.text((x,y),content,font=font(size,bold),anchor=align,fill=color)
    def cell(x,y,content,size=22,color=INK,bold=False):
        text(x,y,content,size,color,bold,'mm')
    def rule(y):
        d.line((44,y,1696,y),fill=RULE,width=2)
    def name(x,y,a):
        color = TEAL if a=='M0' else AMBER if a=='O' else BLUE
        text(x,y,TAGS[a],22,color,True)
        text(x+87,y,NAMES[a],22,color if a in ('M0','O') else INK,a=='C')
    test = s['test']
    text(50,58,'007M    /    局部匹配能让宠物站得更稳吗？',40,INK,True)
    text(1690,58,'冻结权重    ·    仅仿真    ·    640 × 360',23,DIM,False,'rm')
    text(50,119,'所有方案都按身长移动，Agent Token 不参与定位。首帧模板随脚下位置改变，匹配结果仅用于当前显示。',24,DIM)
    rule(155)
    text(50,201,'移动宠物    /    256 条短片，24,576 步',28,INK,True)
    text(1690,201,'突跳为单步位移误差超过 20 像素。表中位置和位移误差越低越好。',20,DIM,False,'rm')
    text(50,257,'参考策略',22,DIM,True)
    cols = [395,550,704,890,1090,1275,1435,1610]
    heads = ['均值 px','平均身长误差','P95 px','出生点出画 px','同终点分散 px','步误差 px','突跳次数','采纳比例']
    for x,h in zip(cols,heads):
        cell(x,257,h,21,DIM,True)
    for j,a in enumerate(NAMES):
        r = test[a]
        y = 309+54*j
        if a in ('M0','O'):
            d.rounded_rectangle((40,y-24,1700,y+24),9,fill=SOFT if a=='M0' else '#FFF4E4')
        name(50,y,a)
        values = [f"{r['mean']:.2f}",f"{r['mean_l']:.3f}",f"{r['p95']:.2f}",
                  f"{r['exit']:.2f}",f"{r['matched']:.2f}",f"{r['step_px']:.2f}",
                  str(r['jumps']),f"{r['accept']:.1%}" if a!='M0' else '—']
        for k,(x,v) in enumerate(zip(cols,values)):
            col = RED if k==6 and r['jumps']>test['M0']['jumps'] else INK
            cell(x,y,v,24,col,k in (0,6))
    rule(627)
    text(50,676,'相对 M0 的平均误差变化',27,INK,True)
    text(50,722,'原测试集，按相机轨迹配对。负数表示改善。',21,DIM)
    text(935,676,'其他场景的平均误差',27,INK,True)
    text(935,722,'单位为像素，静止组取自 18 条宠物不动的长片。',21,DIM)
    d.line((893,665,893,1015),fill=RULE,width=2)
    tags = ['B','C','R','D']
    effects = [s['contrasts']['test'][a+'-M0'] for a in tags]
    lo = min(-.001,min(e['ci95'][0] for e in effects))
    hi = max(.001,max(e['ci95'][1] for e in effects))
    def sx(v):
        return round(164+365*(v-lo)/(hi-lo))
    d.line((sx(0),788,sx(0),1016),fill=DIM,width=2)
    cell(695,776,'均值差与 95% 区间',20,DIM,True)
    for i,(a,e) in enumerate(zip(tags,effects)):
        y=825+53*i
        text(50,y,TAGS[a],22,BLUE,True)
        left,right= e['ci95']
        v=e['delta']
        x=sx(v)
        d.line((sx(left),y,sx(right),y),fill=BLUE,width=4)
        for z in (sx(left),sx(right)):
            d.line((z,y-8,z,y+8),fill=BLUE,width=3)
        d.ellipse((x-7,y-7,x+7,y+7),fill=BLUE)
        cell(706,y,f'{v:+.3f}  [{left:+.3f}, {right:+.3f}]',20)
    cells = [1120,1275,1430,1590]
    for x,h in zip(cells,('追加短片','偏心出生','全部长片','静止组')):
        cell(x,776,h,20,DIM,True)
    for i,a in enumerate(('M0','B','C','R','D')):
        y=815+46*i
        text(935,y,TAGS[a],21,TEAL if a=='M0' else BLUE,True)
        for x,k in zip(cells,('fresh','unseen','long','sleep')):
            cell(x,y,f"{s[k][a]['mean']:.2f}",22,INK,a=='M0')
    rule(1040)
    z = diagnostic['test']['both_valid']
    text(50,1088,'参考点诊断',23,AMBER,True)
    text(225,1088,f"在两种模板都可查询的 {z['n']:,} 步中，改用仿真提供的首帧位置，原始 E3 均值从 "
         f"{z['errors']['B']['mean']:.2f} 变为 {z['errors']['O']['mean']:.2f} px。该输入仅用于诊断。",22)
    text(50,1147,'M2-C 同时是 M3-A。严格匹配由验证集选定，未通过时使用 M0。原始 E3 的采纳比例按修正幅度超过 0.01 px 统计。',21,DIM)
    text(50,1195,'每一步均计分，含模板超界、低置信度和回退。只在仿真中评估。',21,DIM)
    text(1690,1195,'FAMILIAR     /     007-M',19,DIM,True,'rm')
    return image


if __name__=='__main__':
    data = json.loads((OUT/'scores.json').read_text())
    diag = json.loads((OUT/'diagnostics.json').read_text())
    chart(data,diag).save(OUT/'results.png')
