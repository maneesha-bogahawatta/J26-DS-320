"""Experimental first-warning player. No future video frames or contact labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from src import overlap_monitor as old, crowd_confirmation as cc
from src.foundation_io import write_csv,write_json,sha256
vm=old.vm
bm=old.bm


class Player:
    def __init__(self,fold):
        self.fold=fold
        self.actor=vm.am.mc.DEST/f'fold{fold}.pt'
        self.forecast=bm.watch.forecast.ROOT/f'fold{fold}.pt'
        a,f=[torch.load(path,weights_only=True,map_location='cpu') for path in (self.actor,self.forecast)]
        if f['train']!=a['refs']['train'] or f['dev']!=a['dev']:
            raise ValueError('Mismatched splits')
        seen=set(f['train']+f['dev'])|set(f['used'])
        p=vm.mon.ec.ctl.cpu.p
        self.excluded={r['content_sha256'] for r in p.load_locked(p.LOCKED)
            if r['split']=='test' or r['video_id'] in seen}
        self.excluded.update(r['digest'] for r in bm.d.read(vm.am.sf.ROOT/'frames.json') if r['key'] in seen)
        self.a,self.f=a,f
        self.detector=vm.mon.ec.det.detector()
        self.vision=vm.am.sf.session('vision')
        cfg=bm.d.read(vm.am.sf.WEIGHTS/'preprocessor_config.json')
        self.mean,self.std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]

    def play(self,path,out,first=True):
        if out.exists():
            raise FileExistsError(out)
        digest=sha256(path)
        if digest in self.excluded:
            raise ValueError('Seen or locked video')
        monitor=bm.Monitor(self.f,self.a)
        memory=old.om.em.Memory()
        guard=vm.mon.SceneChangeGuard()
        gate=old.om.Gate()
        confirm=cc.Confirm()
        timeline=[]
        with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(1) as worker:
            start=time.perf_counter()
            ring=vm.Ahead(pool,start,True)
            for step in vm.mon.frames(path,ring.add):
                t,frame=step['t'],step['raw']
                code=worker.submit(vm.am.encode,frame,self.vision,self.mean,self.std)
                guard.update(frame)
                boxes=vm.mon.ec.det.observe(self.detector,frame)
                x=monitor.step(t,torch.from_numpy(code.result()),step['segment'])
                actor=x['actor_warning']
                entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
                stats=ring.stats(t,pool,ring.cache) if actor else {}
                event=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],vm.veto.accept(actor,stats))
                previous=confirm.pending
                alert=confirm.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],event['warning'])
                if alert:
                    print(f'Research warning at {t:.3f} s of recording. Review required.',flush=True)
                timeline.append(dict(t=t,elapsed=time.perf_counter()-start,people=len(boxes),
                    actor=actor,watch=x['alarm'],entry=entry,merged=event['merged'],support=event['support'],
                    proposal=event['warning'],pending=confirm.pending,confirmed=previous and alert,
                    appearance=x['appearance'],margin=x['margin'],warning=alert))
                if alert and first:
                    break
                if vm.may_warn(monitor.actor.policy,t):
                    ring.prepare(step['frame'])
        if not timeline:
            raise ValueError('Empty recording')
        summary=dict(video=digest,fold=self.fold,actor=sha256(self.actor),forecast=sha256(self.forecast),
              player=sha256(__file__),policy=sha256(cc.__file__),first_only=first,
              decisions=len(timeline),operational=False,pace=True,warnings=[r for r in timeline if r['warning']])
        write_csv(out/'timeline.csv',timeline)
        write_json(out/'summary.json',summary)
        return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',required=True,type=Path)
    p.add_argument('--fold',required=True,type=int,choices=range(5))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--all-warnings',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(1)
    print(Player(args.fold).play(args.video,args.out,not args.all_warnings))
