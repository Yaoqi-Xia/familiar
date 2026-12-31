"""Run the original streaming H3 player with K heads and a clean camera input."""
import argparse
import json
import time
import cv2
import numpy as np

if __package__:
    from . import play_h
else:
    import play_h

TITLE = 'Familiar   /   007-K   /   Projection'
NAMES = dict(A='Original H3', B='Projection', C='Projection only', D='Projection + refit')
WHITE, DARK, ACCENT = (246,246,248), (48,33,20), (100,232,255)


def compose(demo, arm, truth=True):
    """Draw comparison marks on a fresh buffer only after inference."""
    image = np.full((666,960,3),DARK,np.uint8)
    body = image[54:594]
    cv2.resize(cv2.cvtColor(demo.obs.rgb,cv2.COLOR_RGB2BGR),(960,540),dst=body)
    def text(x,y,s,color=WHITE):
        cv2.putText(image,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.58,color,1,cv2.LINE_AA)
    def mark(xy,kind,color):
        if play_h.visible(xy):
            for c,w in ((DARK,5),(color,2)):
                cv2.drawMarker(body,play_h.location(xy),c,kind,24,w,cv2.LINE_AA)
    if truth:
        mark(demo.obs.contact,cv2.MARKER_CROSS,WHITE)
    mark(demo.point,cv2.MARKER_DIAMOND,ACCENT)
    error = np.linalg.norm(demo.point-demo.obs.contact)
    text(18,34,f'007-K   /   {arm}   {NAMES[arm]}',ACCENT)
    text(530,34,f'Desk {demo.scene}     {demo.ticks / 15:5.1f} s')
    text(797,34,f'{error:.2f} px' if truth else 'Estimate')
    text(18,621,'1-4  Model       N  Next desk       R  Restart       T  Truth       Space  Pause       Esc  Exit')
    text(18,650,'Diamond   predicted foot',ACCENT)
    text(323,650,'+   simulator target' if truth else 'Target hidden')
    text(730,650,'Validation replay')
    return image


def benchmark(renderer,player,arm,scene):
    demo = play_h.Demo(renderer,player,scene)
    steps = demo.obs.period
    warmup = 8
    errors, inference, total, valid = [], [], [], []
    for tick in range(steps):
        start = time.perf_counter()
        inference.append(demo.step(None))
        compose(demo,arm)
        total.append(time.perf_counter()-start)
        errors.append(float(np.linalg.norm(demo.point-demo.obs.contact)))
        valid.append(bool(demo.result['valid']))
    timed = np.array(total[warmup:])
    return dict(scene=demo.scene,steps=steps,arm=arm,warmup=warmup,valid=sum(valid),
                mean=float(np.mean(errors)),p95=float(np.percentile(errors,95)),
                fps=float(1/timed.mean()),p95_ms=float(np.percentile(timed,95)*1000),
                model_fps=float(1/np.mean(inference[warmup:])))


def viewer(renderer,player,nets,scenes,index,arm):
    paused,truth = False,True
    def reset():
        player.net = nets[arm]
        return play_h.Demo(renderer,player,scenes[index])
    demo = reset()
    try:
        while True:
            start = time.perf_counter()
            if not paused and demo.ticks < demo.obs.period:
                demo.step(None)
            cv2.imshow(TITLE,compose(demo,arm,truth))
            key = cv2.waitKey(max(1,int(1000*(1/15-time.perf_counter()+start)))) & 255
            if key == 27 or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                break
            c = chr(key).upper()
            if c in '1234NR':
                if c=='N':
                    index = (index+1)%len(scenes)
                if c in '1234':
                    arm = 'ABCD'[int(c)-1]
                demo,paused = reset(),False
            elif c=='T':
                truth = not truth
            elif c==' ':
                paused = not paused
    finally:
        cv2.destroyAllWindows()


def main():
    if __package__:
        from . import runtime_h, tracks_h, train_h, train_k
    else:
        import runtime_h, tracks_h, train_h, train_k
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--scene',type=int,default=0)
    parser.add_argument('--arm',choices=NAMES,default='D')
    args = parser.parse_args()
    scenes = play_h.scenes(tracks_h.ROOT/'data_h')
    if not 0 <= args.scene < len(scenes):
        parser.error('Unknown validation scene')
    cv2.setNumThreads(1)
    player = runtime_h.Player(tracks_h.OUT,'H3')
    folder = train_k.k.OUT/'seed_70801'
    nets = dict(A=player.net)
    for arm in 'BCD':
        nets[arm] = train_k.restore(folder,arm,player.device)
    with play_h.Renderer() as renderer:
        if args.headless:
            results = {}
            for arm,net in nets.items():
                player.net = net
                results[arm] = benchmark(renderer,player,arm,scenes[args.scene])
                print(json.dumps(results[arm]))
            train_h.json_write(train_k.k.OUT/f'runtime_{args.scene:04d}.json',results)
        else:
            viewer(renderer,player,nets,scenes,args.scene,args.arm)


if __name__ == '__main__':
    main()
