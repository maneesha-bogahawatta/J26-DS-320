"""Experimental delayed confirmation. Both views are past-only. No contact inputs."""
import argparse
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import torch
from src import crowd_player as cp,phase_confirm as pc
from src.foundation_io import write_csv,write_json,sha256

vm=cp.vm


class Decision:
    def __init__(self):
        self.last=None
        self.pending=None
        self.fire=-float('inf')

    def step(self,t,scene,proposal,support):
        if self.last is not None:
            u,c=self.last
            if t<=u:
                raise ValueError('Timestamp regression')
            if scene!=c or t-u>.6:
                self.pending=None
        self.last=t,scene
        if self.pending is not None and t-self.pending>5:
            self.pending=None
        if proposal and self.pending is None:
            self.pending=t
        if self.pending is not None and support and t-self.fire>=5-1e-9:
            self.fire=t
            self.pending=None
            return True
        return False


class Offset:
    def __init__(self,player):
        self.p=player
        self.monitor=vm.am.Monitor(player.a)
        self.scene=vm.mon.SceneChangeGuard()

    def step(self,t,frame):
        self.scene.update(frame)
        x=vm.am.encode(frame,self.p.vision,self.p.mean,self.p.std)
        v=self.monitor.update(t,torch.from_numpy(x),self.scene.cuts)
        return dict(t=t,scene=self.scene.cuts,appearance=v['smoothed'],margin=v['motion_margin'])


def play(player,path,out,pace=True):
    if out.exists():
        raise FileExistsError(out)
    digest=sha256(path)
    if digest in player.excluded:
        raise ValueError('Seen or locked input')
    secondary=Offset(player)
    policy=Decision()
    monitor=cp.bm.Monitor(player.f,player.a)
    memory=cp.old.om.em.Memory()
    guard=vm.mon.SceneChangeGuard()
    gate=cp.old.om.Gate()
    confirm=cp.cc.Confirm()
    frames=deque()
    timeline=[]
    with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(2) as worker:
        start=time.perf_counter()
        ring=vm.Ahead(pool,start,pace)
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
            warning=policy.step(t,scene,proposal,support)
            if warning:
                print(f'Review recording at {t:.3f} s. Research warning only.',flush=True)
            timeline.append(dict(t=t,offset=check['t'] if check else None,proposal=proposal,
                                 support=support,warning=warning,elapsed=time.perf_counter()-start))
            if warning:
                break
            if vm.may_warn(monitor.actor.policy,t):
                ring.prepare(step['frame'])
    if not timeline:
        raise ValueError('No frames')
    write_csv(out/'trace.csv',timeline)
    write_json(out/'receipt.json',dict(video=digest,code=sha256(__file__),fold=player.fold,
        actor=sha256(player.actor),forecast=sha256(player.forecast),paced=pace,last=timeline[-1]))
    print(timeline[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fold',type=int,default=0,choices=range(5))
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    play(cp.Player(args.fold),args.video,args.out)
