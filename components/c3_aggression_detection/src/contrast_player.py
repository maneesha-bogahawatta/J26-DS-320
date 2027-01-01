"""Opt-in CPU research warning from a paced recording, without onset metadata."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import math
import cv2
import torch
from src import phase_player as pp, normal_contrast as n, research_alarm
from src.foundation_io import sha256, write_csv, write_json

cp, vm, pc = pp.cp, pp.vm, pp.pc
Decision, Offset = pp.Decision, pp.Offset


def load_head(player):
    path=n.OUT/f'fold{player.fold}.json'
    plan=n.read(n.OUT/'plan.json')
    meta=n.read(path)
    receipt=n.ns.OUT/'receipt.json'
    if (plan['code']!=sha256(n.__file__) or plan['normal']!=sha256(receipt)
        or meta['train']!=player.f['train'] or meta['normal']!=sorted(n.read(receipt))
        or set(meta['normal'])-set(meta['train'])):
        raise ValueError('Contrast training or fold mismatch')
    h=meta['heads']['expanded']
    w,b=torch.tensor(h['w'],dtype=torch.double),float(h['b'])
    if w.shape!=(512,) or not torch.isfinite(w).all() or not math.isfinite(b):
        raise ValueError('Invalid contrast parameters')
    return w,b,sha256(path)


def margin(history,w,b):
    q=n.inputs(torch.stack(list(history)[-8:]))[-1]
    score=float(q@w-b)
    if not math.isfinite(score):
        raise ValueError('Invalid contrast score')
    return score


def stream(player,path,head,sound=False):
    w,b,_=head
    secondary=Offset(player)
    policy=Decision()
    monitor=cp.bm.Monitor(player.f,player.a)
    memory=cp.old.om.em.Memory()
    guard=vm.mon.SceneChangeGuard()
    gate=cp.old.om.Gate()
    confirm=cp.cc.Confirm()
    frames=deque()
    with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(2) as worker:
        start=time.perf_counter()
        ring=vm.Ahead(pool,start,True)
        def observe(i,fps,image):
            ring.add(i,fps,image)
            frames.append((i,fps,image))
            while i-frames[0][0]>fps*.5+1:
                frames.popleft()
        for step in vm.mon.frames(path,observe):
            t,frame=step['t'],step['raw']
            code=worker.submit(vm.am.encode,frame,player.vision,player.mean,player.std)
            other=None
            if t>=.2:
                i,fps,prior=next(v for v in reversed(frames) if v[0]/v[1]<=t-.2+1e-9)
                other=worker.submit(secondary.step,i/fps,prior)
            guard.update(frame)
            boxes=vm.mon.ec.det.observe(player.detector,frame)
            x=monitor.step(t,torch.from_numpy(code.result()),step['segment'])
            actor=x['actor_warning']
            entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
            stats=ring.stats(t,pool,ring.cache) if actor else {}
            event=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],vm.veto.accept(actor,stats))
            proposal=confirm.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],event['warning'])
            check=other.result() if other else None
            support=bool(check and pc.support(check))
            scene=(step['segment'],guard.cuts,check['scene'] if check else None)
            score=margin(monitor.actor.history,w,b) if proposal else None
            accepted=score is not None and score>0
            warning=policy.step(t,scene,accepted,support)
            signal='none'
            if warning:
                print(f'Research warning at frame time {t:.3f}s. Review recording.',flush=True)
                signal=research_alarm.notify(sound)
            yield dict(t=t,offset=check['t'] if check else None,proposal=bool(proposal),
                       margin=score,accepted=accepted,support=support,warning=warning,
                       signal=signal,elapsed=time.perf_counter()-start)
            if warning:
                return
            if vm.may_warn(monitor.actor.policy,t):
                ring.prepare(step['frame'])


def play(player,path,out,sound=False,stop=None):
    if out.exists():
        raise FileExistsError(out)
    digest=sha256(path)
    if digest in player.excluded:
        raise ValueError('Seen or locked video')
    head=load_head(player)
    trace=[]
    frames=stream(player,path,head,sound)
    try:
        for row in frames:
            trace.append(row)
            if stop and stop(row['t']):
                break
    finally:
        frames.close()
    if not trace:
        raise ValueError('Empty recording')
    write_csv(out/'trace.csv',trace)
    write_json(out/'receipt.json',dict(video=digest,code=sha256(__file__),phase=sha256(pp.__file__),
        fold=player.fold,actor=sha256(player.actor),forecast=sha256(player.forecast),
        contrast=head[2],trace=sha256(out/'trace.csv'),paced=True,last=trace[-1],limited=stop is not None))
    if not trace[-1]['warning']:
        print('No warning in the processed interval. Violence remains possible.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--fold',type=int,default=0,choices=range(5))
    p.add_argument('--out',type=Path,default=Path('outputs')/time.strftime('contrast_%Y%m%d_%H%M%S'))
    p.add_argument('--sound',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    play(cp.Player(args.fold),args.video,args.out,args.sound)
    print(args.out)
