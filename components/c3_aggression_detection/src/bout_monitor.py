"""Paced research replay. Presentation timing is measured after model startup."""
import argparse
from collections import deque
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from src import bout_watch as watch, actor_monitor as am
from src.foundation_io import sha256,write_csv,write_json

d=watch.d


class Monitor:
    def __init__(self,model,actor):
        self.frames=deque(maxlen=14)
        self.previous=None
        self.last=-np.inf
        self.actor=am.Monitor(actor)
        self.gate=watch.Watch(np.inf)
        self.axes=model['axes']
        self.level=model['level'][-1].item()

    def step(self,t,code,segment):
        if self.previous!=segment:
            self.frames.clear()
        self.previous=segment
        self.frames.append(code.double())
        score=watch.forecast.scores(torch.stack(list(self.frames)),self.axes)[-1,-1].item()
        proposal=score>self.level and t-self.last>=5-1e-9
        if proposal:
            self.last=t
        x=self.actor.update(t,code,segment)
        alert='appearance' in self.gate.step(t,segment,None,x['smoothed'],x['motion_margin'],proposal)
        return dict(t=t,segment=segment,score=score,proposal=proposal,alarm=alert,
                    appearance=x['smoothed'],margin=x['motion_margin'],actor_warning=x['warning'])


def run(path,fold,out,pace):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    digest=sha256(path)
    ctl=d.mem.tr.ind.ec.ctl.cpu.p
    ck=watch.forecast.ROOT/f'fold{fold}.pt'
    actor=am.mc.DEST/f'fold{fold}.pt'
    m,a=[torch.load(p,map_location='cpu',weights_only=True) for p in (ck,actor)]
    if m['train']!=a['refs']['train'] or m['dev']!=a['dev']:
        raise ValueError('Mismatched folds')
    used=set(m['train']+m['dev'])
    if (any(v['content_sha256']==digest and (v['split']=='test' or v['video_id'] in used)
            for v in ctl.load_locked(ctl.LOCKED)) or any(v['digest']==digest and v['key'] in used
            for v in d.read(am.sf.ROOT/'frames.json'))):
        raise ValueError('Seen or locked recording')
    monitor=Monitor(m,a)
    cfg=d.read(am.sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    vision=am.sf.session('vision')
    timeline=[]
    start=time.perf_counter()
    for t,frame,segment in am.video_stream(path):
        if pace:
            time.sleep(max(0.,start+t-time.perf_counter()))
        code=torch.from_numpy(am.encode(frame,vision,mean,std))
        row=monitor.step(t,code,segment)
        if row['alarm']:
            print(f'Recorded research warning at {t:.3f} seconds. Review required.',flush=True)
        timeline.append(dict(**row,elapsed=time.perf_counter()-start))
    if not timeline:
        raise ValueError('Empty input')
    result=dict(research_only=True,operational=False,video=digest,fold=fold,pace=pace,
              forecast=sha256(ck),actor=sha256(actor),script=sha256(__file__),
              proposals=[r['t'] for r in timeline if r['proposal']],
              warnings=[r['t'] for r in timeline if r['alarm']],
              delivery=[r['elapsed'] for r in timeline if r['alarm']],
              decisions=len(timeline),last_t=timeline[-1]['t'])
    write_csv(out/'timeline.csv',timeline)
    write_json(out/'summary.json',result)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--pace',action='store_true')
    a=p.parse_args()
    run(a.video,a.fold,a.out,a.pace)
