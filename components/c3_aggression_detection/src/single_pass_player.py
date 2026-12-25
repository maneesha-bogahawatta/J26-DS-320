"""One paced decoder with staggered RGB encoding for the frozen recurrence policy."""
import argparse
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import cv2
from src import recurrence_player as old
from src.foundation_io import sha256,write_csv,write_json

c,tile,rec=old.c,old.tile,old.rec
vm,cp=c.vm,c.cp


def offset_id(index,fps):
    return math.floor((index/fps-.2+1e-9)*fps)


def next_offset(index,fps):
    target=index+math.ceil((.4-1e-8)*fps)
    if fps>15:
        tick=math.floor(((target-1)/fps+1e-9)*15)+1
        target=math.ceil((tick/15-1e-9)*fps)
    return offset_id(target,fps)


class Player(old.Player):
    def __init__(self,fold):
        super().__init__(fold)
        self.hashes['single_pass']=sha256(__file__)

    def play(self,path,out,sound=False,stop=None):
        if out.exists():
            raise FileExistsError(out)
        digest=sha256(path)
        player=self.primary
        if digest in player.excluded:
            raise ValueError('Seen or locked input')
        w,b,_=self.head
        motion=tile.Stream()
        history=rec.History()
        secondary=c.Offset(player)
        policy=c.Decision()
        monitor=cp.bm.Monitor(player.f,player.a)
        memory=cp.old.om.em.Memory()
        guard=vm.mon.SceneChangeGuard()
        gate=cp.old.om.Gate()
        confirm=cp.cc.Confirm()
        trace=[]
        frames=deque()
        target=None
        pending=None
        with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(2) as workers:
            start=time.perf_counter()
            ring=vm.Ahead(pool,start,True)
            def encode(frame):
                return vm.am.encode(frame,player.vision,player.mean,player.std)
            def observe(index,fps,image):
                nonlocal pending
                ring.add(index,fps,image)
                motion.observe(index,fps,image)
                frames.append((index,image))
                while index-frames[0][0]>fps*.5+1:
                    frames.popleft()
                # Speculate only on an arrived frame. No state changes until
                # the decision clock confirms the exact lookback index.
                if index==target:
                    pending=(index,workers.submit(encode,image))
            for step in vm.mon.frames(path,observe):
                t,index,frame=step['t'],step['frame'],step['raw']
                code=workers.submit(encode,frame)
                target=next_offset(index,ring.fps)
                check=None
                ahead=False
                if t>=.2:
                    j=offset_id(index,ring.fps)
                    earlier=dict(frames)[j]
                    ahead=pending is not None and pending[0]==j
                    other=pending[1] if ahead else workers.submit(encode,earlier)
                    secondary.scene.update(earlier)
                guard.update(frame)
                boxes=vm.mon.ec.det.observe(player.detector,frame)
                sample=motion.step(index)
                evidence=history.step(t,motion.guard.cuts,sample[0][0] if sample else None)
                novel=bool(evidence and evidence['novel'])
                score=reverse=static=None
                triggered=False
                if sample:
                    a=sample[0]
                    score,reverse,static=old.m.predict(self.nets,torch.cat([a,tile.order.reverse(a),tile.order.repeat(a)])).tolist()
                    triggered=novel and score>self.level and max(reverse,static)<=0
                if t>=.2:
                    obs=secondary.monitor.update(j/ring.fps,torch.from_numpy(other.result()),secondary.scene.cuts)
                    check=dict(scene=secondary.scene.cuts,appearance=obs['smoothed'],margin=obs['motion_margin'])
                pending=None
                x=monitor.step(t,torch.from_numpy(code.result()),step['segment'])
                actor=x['actor_warning']
                entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
                stats=ring.stats(t,pool,ring.cache) if actor else {}
                event=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],vm.veto.accept(actor,stats))
                proposal=confirm.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],event['warning'])
                scene=(step['segment'],guard.cuts,check['scene'] if check else None)
                margin=c.margin(monitor.actor.history,w,b) if proposal else None
                primary=policy.step(t,scene,margin is not None and margin>0,bool(check and c.pc.support(check)))
                branch='contrast' if primary else 'motion' if triggered else ''
                if branch:
                    print(f'Research warning ({branch}) at {t:.3f}s. Review recording.',flush=True)
                signal=c.research_alarm.notify(sound) if branch else 'none'
                trace.append(dict(t=t,elapsed=time.perf_counter()-start,branch=branch,signal=signal,
                    primary=primary,margin=margin,score=score,reverse=reverse,static=static,novel=novel,
                    energy=evidence and evidence['energy'],similarity=evidence and evidence['similarity'],ahead=ahead))
                if branch or (stop and stop(t)):
                    break
                if vm.may_warn(monitor.actor.policy,t):
                    ring.prepare(index)
        if not trace:
            raise ValueError('Empty recording')
        write_csv(out/'trace.csv',trace)
        write_json(out/'receipt.json',dict(video=digest,fold=self.fold,hashes=self.hashes,
            trace=sha256(out/'trace.csv'),level=self.level,last=trace[-1],limited=stop is not None))
        if not trace[-1]['branch']:
            print('No warning during this interval. Violence remains possible.',flush=True)
        return trace[-1]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--out',type=Path,default=rec.OUT/time.strftime('single_%Y%m%d_%H%M%S'))
    p.add_argument('--sound',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    print(Player(args.fold).play(args.video,args.out,args.sound))
    print(args.out)
