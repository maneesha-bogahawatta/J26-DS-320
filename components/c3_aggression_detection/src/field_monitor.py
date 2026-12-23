"""CPU replay with a bounded frame buffer and a trained full-width motion head."""
import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from src import field_trial as trial, entry_monitor as mon
from src.foundation_io import sha256,write_csv,write_json

fc=trial.fc


class Stream:
    def __init__(self,model):
        self.motion=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.guard=mon.SceneChangeGuard()
        self.images=deque()
        self.values=deque(maxlen=9)
        self.model=model
        self.last=-np.inf
        self.trigger=-np.inf
        self.index=-1
        self.fps=None

    def add(self,i,fps,frame):
        if i!=self.index+1 or (self.fps is not None and self.fps!=fps):
            raise ValueError('Frame gap or clock change')
        self.index=i
        self.fps=fps
        self.images.append((i,frame))
        while i-self.images[0][0]>round(fps*.125):
            self.images.popleft()

    def score(self,t):
        if t<=self.last or abs(self.index/self.fps-t)>1e-6:
            raise ValueError('Decision clock')
        self.last=t
        pair=[cv2.resize(im,fc.SIZE,interpolation=cv2.INTER_AREA)
              for _,im in (self.images[0],self.images[-1])]
        if not self.values:
            self.guard.update(pair[1])
            value=None
        else:
            self.guard.update(pair[0])
            cut=self.guard.update(pair[1])
            value=None if cut else fc.measure(*(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in pair),self.motion)
        self.values.append((np.zeros_like(fc.POINTS) if value is None else
                            (value*self.fps/round(.125*self.fps)).astype(np.float32),
                            value is not None,self.guard.cuts))
        x,valid=trial.descriptors(*(torch.from_numpy(np.asarray(a)) for a in zip(*self.values)),'full')
        if not valid[-1]:
            return None,False
        score=trial.d.score(x[-1:],self.model).item()
        emit=score>self.model['level'] and t-self.trigger>=5-1e-9
        if emit:
            self.trigger=t
        return score,bool(emit)


def run(video,fold,out,pace=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    digest=sha256(video)
    p=mon.ec.ctl.cpu.p
    if any(r['split']=='test' and digest==r['content_sha256'] for r in p.load_locked(p.LOCKED)):
        raise ValueError('Locked test excluded')
    ck=trial.ROOT/f'fold{fold}.pt'
    state=torch.load(ck,weights_only=True,map_location='cpu')
    sources=trial.d.read(fc.ROOT/'plan.json')['sources']
    if any(sources[k]==digest for k in state['train']+state['excluded']+state['dev']):
        raise ValueError('Seen source excluded')
    if out.exists():
        raise FileExistsError(out)
    s=Stream(state['models']['full'])
    timeline=[]
    start=time.perf_counter()
    def ingest(index,fps,frame):
        if pace:
            time.sleep(max(0.,start+index/fps-time.perf_counter()))
        s.add(index,fps,frame)
    for step in mon.frames(video,ingest):
        before=time.perf_counter()
        score,alarm=s.score(step['t'])
        now=time.perf_counter()
        if alarm:
            print('Recorded research candidate',step['t'],flush=True)
        timeline.append(dict(t=step['t'],score=score,warning=alarm,step_ms=1000*(now-before),
                             elapsed=time.perf_counter()-start))
    elapsed=time.perf_counter()-start
    if not timeline:
        raise ValueError('Empty recording')
    write_csv(out/'timeline.csv',timeline)
    info=dict(research_only=True,digest=digest,checkpoint=sha256(ck),fold=fold,pace=pace,
              script=sha256(__file__),delivery=[r['elapsed'] for r in timeline if r['warning']],
              elapsed=elapsed,decisions=len(timeline),last_t=timeline[-1]['t'],
              p95_ms=float(np.percentile([r['step_ms'] for r in timeline],95)),
              warnings=[r['t'] for r in timeline if r['warning']])
    write_json(out/'summary.json',info)
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--pace',action='store_true')
    a=p.parse_args()
    run(a.video,a.fold,a.out,a.pace)
