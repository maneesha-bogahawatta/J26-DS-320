"""Recorded-video prototype, no reference labels used by the warning logic."""
import argparse
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path

import torch
import cv2
import numpy as np
from src import actor_monitor as am, entry_monitor as mon, entry_veto as veto
from src.foundation_io import write_json,write_csv,sha256


class Ring:
    def __init__(self):
        self.history = deque()
        self.fps = None

    def add(self,index,fps,frame):
        self.fps = fps
        while self.history and index-self.history[0][0]>5*fps+1:
            self.history.popleft()
        self.history.append((index,veto.b.flow.gray(frame)))

    def stats(self,t,pool=None,cache=None):
        images = dict(self.history)
        ids = am.sf.frame_numbers([t-j/8 for j in range(40,-1,-1) if t-j/8>=0],self.fps)
        guard = mon.SceneChangeGuard()
        pairs = []
        last = None
        for i in ids:
            frame = images[i]
            if guard.update(cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)):
                pairs = []
            elif last is not None:
                pairs.append((last,i))
            last = i
        if pool is None:
            return veto.b.evidence([veto.b.motion(images[a],images[b]) for a,b in pairs])
        jobs = [cache[a,b] if cache is not None and (a,b) in cache else
                pool.submit(veto.b.motion,images[a],images[b]) for a,b in pairs]
        return veto.b.evidence([job.result() for job in jobs])


def may_warn(policy,t):
    """Scheduling hint only. A missed hint uses the exact on-demand path."""
    recent = list(policy.history)[1-policy.history.maxlen:]
    return (len(recent)==policy.history.maxlen-1
            and (policy.pending is not None or not policy.previous.endswith('_ALERT'))
            and any(hit[0] for hit in recent)
            and t+.6 >= policy.last_alert+policy.cooldown_s)


class Ahead(Ring):
    """Schedule work on arrived frames only. Missing pairs fall back to synchronous scoring."""
    def __init__(self,pool,start,pace):
        super().__init__()
        self.pool,self.start,self.pace = pool,start,pace
        self.cache = {}
        self.pending = {}
        self.scheduled = 0

    def add(self,index,fps,frame):
        if self.pace:
            time.sleep(max(0.,self.start+index/fps-time.perf_counter()))
        super().add(index,fps,frame)
        if index in self.pending:
            a = self.pending.pop(index)
            self.cache[a,index] = self.pool.submit(veto.b.motion,dict(self.history)[a],self.history[-1][1])

    def prepare(self,index):
        # Predict the next decision tick from the 15 Hz sampler. A wrong guess
        # only costs compute, since lookup always uses the actual timestamp.
        import math
        self.scheduled += 1
        fps = self.fps
        target = index+math.ceil((.4-1e-8)*fps)
        if fps>15:
            tick = math.floor(((target-1)/fps+1e-9)*15)+1
            target = math.ceil((tick/15-1e-9)*fps)
        t = target/fps
        ids = am.sf.frame_numbers([t-j/8 for j in range(40,-1,-1) if t-j/8>=0],fps)
        images = dict(self.history)
        old,self.cache = self.cache,{}
        self.pending.clear()
        for a,b in zip(ids,ids[1:]):
            if b>index:
                self.pending[b] = a
            elif (a,b) in old:
                self.cache[a,b] = old.pop((a,b))
            else:
                self.cache[a,b] = self.pool.submit(veto.b.motion,images[a],images[b])
        for job in old.values():
            job.cancel()


def run(path,out,fold,threads,actor_only=False,pace=False,ahead=False):
    if out.exists():
        raise FileExistsError(out)
    digest = sha256(path)
    p = mon.ec.ctl.cpu.p
    if any(r['split']=='test' and r['content_sha256']==digest for r in p.load_locked(p.LOCKED)):
        raise ValueError('Locked video')
    cv2.setNumThreads(1)
    detector = mon.ec.det.detector()
    torch.set_num_threads(1)
    v1 = None if actor_only else mon.ec.Predictor(*mon.ec.head(fold))
    ck = am.mc.DEST/f'fold{fold}.pt'
    actor = am.Monitor(torch.load(ck,map_location='cpu',weights_only=True))
    cfg = veto.b.read(am.sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    vision = am.sf.session('vision')
    ring = Ring()
    memory = veto.b.em.Memory()
    guard = mon.SceneChangeGuard()
    last = -np.inf
    rows = []
    with (nullcontext() if actor_only else mon.Encoder(threads)) as enc, ThreadPoolExecutor(max_workers=threads) as pool, ThreadPoolExecutor(max_workers=1) as vision_worker:
        start = time.perf_counter()
        if ahead:
            ring = Ahead(pool,start,pace)
        for step in mon.frames(path,ring.add):
            t,frame = step['t'],step['raw']
            if pace and not ahead:
                time.sleep(max(0.,start+t-time.perf_counter()))
            if enc is not None and step['clip'] is not None:
                enc.send(step['clip'])
            code = vision_worker.submit(am.encode,frame,vision,mean,std) if ahead else None
            if not ahead:
                clip = torch.from_numpy(am.encode(frame,vision,mean,std))
            guard.update(frame)
            boxes = mon.ec.det.observe(detector,frame)
            if ahead:
                clip = torch.from_numpy(code.result())
            proposal = actor.update(t,clip,step['segment'])['warning']
            rgb = ({'candidate':False} if v1 is None else
                   v1.update(t,None if step['clip'] is None else enc.receive(),step['segment']))
            transition = bool(memory.step(t,guard.cuts,boxes,rgb['candidate'],proposal))
            stats = ring.stats(t,pool,ring.cache if ahead else None) if transition else {}
            emit = veto.accept(transition,stats) and t-last>=5-1e-9
            if emit:
                last = t
                print(f'Recorded research warning at {t:.3f} s, review required',flush=True)
            rows.append(dict(t=t,frame=step['frame'],V1=rgb['candidate'],actor=proposal,
                transition=transition,burst=stats.get('burst'),warning=emit,elapsed=time.perf_counter()-start))
            if ahead and (may_warn(actor.policy,t) or
                          (v1 is not None and may_warn(v1.policy,t))):
                ring.prepare(step['frame'])
    if not rows:
        raise ValueError('Empty recording')
    summary = dict(video=digest,fold=fold,actor_checkpoint=sha256(ck),decisions=len(rows),
        elapsed=rows[-1]['elapsed'],last_time=rows[-1]['t'],warnings=[r for r in rows if r['warning']],
        operational=False,posthoc=True,actor_only=actor_only,playback_paced=pace,
        ahead=ahead,threads=threads,script=sha256(__file__),
        scheduled=ring.scheduled if ahead else 0)
    write_csv(out/'timeline.csv',rows)
    write_json(out/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fold',type=int,choices=range(5),required=True)
    parser.add_argument('--threads',type=int,choices=range(1,9),default=4)
    parser.add_argument('--actor-only',action='store_true')
    parser.add_argument('--pace',action='store_true')
    parser.add_argument('--ahead',action='store_true')
    a = parser.parse_args()
    run(a.video,a.out,a.fold,a.threads,a.actor_only,a.pace,a.ahead)
