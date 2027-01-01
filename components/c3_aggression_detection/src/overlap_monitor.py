"""Experimental CPU player with overlap history. Does not read timing labels."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import torch
import numpy as np
from src import veto_monitor as vm, bout_monitor as bm, overlap_memory as om
from src.foundation_io import write_json,write_csv,sha256


def run(path,fold,out,first_only=True):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    digest=sha256(path)
    actor=vm.am.mc.DEST/f'fold{fold}.pt'
    forecast=bm.watch.forecast.ROOT/f'fold{fold}.pt'
    a,f=[torch.load(p,map_location='cpu',weights_only=True) for p in (actor,forecast)]
    if f['train']!=a['refs']['train'] or f['dev']!=a['dev']:
        raise ValueError('Split mismatch')
    seen=set(f['train']+f['dev'])|set(f['used'])
    p=vm.mon.ec.ctl.cpu.p
    if (any(r['content_sha256']==digest and (r['split']=='test' or r['video_id'] in seen)
            for r in p.load_locked(p.LOCKED)) or
        any(r['digest']==digest and r['key'] in seen for r in bm.d.read(vm.am.sf.ROOT/'frames.json'))):
        raise ValueError('Seen or locked input')
    monitor=bm.Monitor(f,a)
    detector=vm.mon.ec.det.detector()
    vision=vm.am.sf.session('vision')
    cfg=bm.d.read(vm.am.sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    guard=vm.mon.SceneChangeGuard()
    memory=om.em.Memory()
    gate=om.Gate()
    timeline=[]
    with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(1) as worker:
        start=time.perf_counter()
        ring=vm.Ahead(pool,start,True)
        for step in vm.mon.frames(path,ring.add):
            t,frame=step['t'],step['raw']
            code=worker.submit(vm.am.encode,frame,vision,mean,std)
            guard.update(frame)
            boxes=vm.mon.ec.det.observe(detector,frame)
            result=monitor.step(t,torch.from_numpy(code.result()),step['segment'])
            trigger=result['actor_warning']
            entry=bool(memory.step(t,guard.cuts,boxes,False,trigger))
            # Motion is checked on every actor proposal, including a disappearing pair.
            stats=ring.stats(t,pool,ring.cache) if trigger else {}
            state=gate.step(t,guard.cuts,boxes,trigger,entry,result['alarm'],vm.veto.accept(trigger,stats))
            if state['warning']:
                print(f'Research warning at frame time {t:.3f} s. Review required.',flush=True)
            timeline.append(dict(t=t,elapsed=time.perf_counter()-start,people=len(boxes),actor=trigger,
                                 entry=entry,watch=result['alarm'],burst=stats.get('burst'),**state))
            if state['warning'] and first_only:
                break
            if vm.may_warn(monitor.actor.policy,t):
                ring.prepare(step['frame'])
    if not timeline:
        raise ValueError('Empty input')
    summary=dict(video=digest,fold=fold,actor=sha256(actor),forecast=sha256(forecast),
                 script=sha256(__file__),policy=sha256(om.__file__),decisions=len(timeline),
                 first_only=first_only,operational=False,pace=True,
                 warnings=[r for r in timeline if r['warning']])
    write_csv(out/'timeline.csv',timeline)
    write_json(out/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--video',type=Path,required=True)
    cli.add_argument('--fold',type=int,required=True,choices=range(5))
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--all-warnings',action='store_true')
    args=cli.parse_args()
    run(args.video,args.fold,args.out,not args.all_warnings)
