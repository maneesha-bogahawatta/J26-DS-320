"""Paced first-warning check for the isolated temporal-order branch."""
import argparse
import time
from pathlib import Path
from collections import deque
import cv2
import numpy as np
import torch
from src import motion_tile_order as order,entry_monitor
from src.foundation_io import sha256,write_json,write_csv

m=order.m
fc=m.fc


class Stream:
    def __init__(self):
        self.frames=deque(maxlen=40)
        self.history=deque(maxlen=3)
        self.guard=fc.SceneChangeGuard()
        self.engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def observe(self,i,fps,image):
        self.fps=fps
        self.frames.append((i,image))

    def image(self,image):
        small=cv2.resize(image,fc.SIZE,interpolation=cv2.INTER_AREA)
        self.guard.update(small)
        return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)

    def step(self,index):
        if index!=self.frames[-1][0]:
            raise ValueError('Noncausal frame')
        lag=max(1,round(.125*self.fps))
        if index==0:
            self.image(self.frames[-1][1])
            return None
        old=self.image(self.frames[-1-lag][1])
        seg=self.guard.cuts
        now=self.image(self.frames[-1][1])
        v=fc.measure(old,now,self.engine) if seg==self.guard.cuts else None
        if v is None:
            self.history.clear()
            return None
        self.history.append((index/self.fps,self.guard.cuts,v*self.fps/lag))
        if len(self.history)<3:
            return None
        t,s,fields=zip(*self.history)
        _,x,xy=m.regions(torch.from_numpy(np.stack(fields)),torch.ones(3,dtype=torch.bool),
                         torch.tensor(s),torch.tensor(t,dtype=torch.double))
        return (x,xy[0].tolist()) if len(x) else None


def play(path,fold,out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    digest=sha256(path)
    ck=m.OUT/f'fold{fold}.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True)
    sources=fc.sources()
    lock=m.prior.pc.cp.vm.mon.ec.ctl.cpu.p
    if (digest in {sources[k]['digest'] for k in state['train']+state['dev']}
        or digest in {r['content_sha256'] for r in lock.load_locked(lock.LOCKED) if r['split']=='test'}):
        raise ValueError('Excluded recording')
    nets=[]
    for s in state['models']:
        net=m.network()
        net.load_state_dict(s)
        nets.append(net.eval())
    stream=Stream()
    trace=[]
    start=time.perf_counter()
    for step in entry_monitor.frames(path,stream.observe):
        t=step['t']
        time.sleep(max(0,start+t-time.perf_counter()))
        sample=stream.step(step['frame'])
        score=reverse=static=xy=None
        alarm=False
        if sample is not None:
            x,xy=sample
            score,reverse,static=m.predict(nets,torch.cat([x,order.reverse(x),order.repeat(x)])).tolist()
            alarm=score>state['level'] and max(reverse,static)<=0
        if alarm:
            print(f'Experimental motion warning at {t:.3f}s. Review recording.',flush=True)
        trace.append(dict(t=t,elapsed=time.perf_counter()-start,score=score,reverse=reverse,
                          static=static,xy=xy,alarm=alarm))
        if alarm:
            break
    if not trace:
        raise ValueError('Empty recording')
    write_csv(out/'trace.csv',trace)
    write_json(out/'receipt.json',dict(video=digest,fold=fold,checkpoint=sha256(ck),level=state['level'],
               code=sha256(__file__),trace=sha256(out/'trace.csv'),last=trace[-1]))
    print(trace[-1])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--out',type=Path,default=m.OUT/time.strftime('play_%Y%m%d_%H%M%S'))
    args=p.parse_args()
    play(args.video,args.fold,args.out)
