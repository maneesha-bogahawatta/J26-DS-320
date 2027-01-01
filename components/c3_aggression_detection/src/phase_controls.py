"""Fixed shifted control cohort. Reuse the primary CPU feature and alarm routines."""
import math
from pathlib import Path
import cv2
import torch
import numpy as np
from src import phase_player as pp,field_cache as fc
from src.foundation_io import write_json,sha256

cp=pp.cp
read=cp.cc.read
OUT=Path('outputs/phase_controls_20261225')


def schedule():
    sources=fc.sources()
    folds={r['key']:r['fold'] for r in read(cp.cc.trial.ROOT/'results.json')}
    rows=[]
    for r in read(cp.cc.ROOT/'results.json'):
        if r['cohort'] not in ('main','extra','fresh'):
            continue
        k=r['key']
        source=sources[k]
        start=source['times'][0]
        path=source['video']
        cap=cv2.VideoCapture(path)
        fps=cap.get(5)
        length=cap.get(7)/fps
        cap.release()
        if fps not in (25,30) or abs(start*fps-round(start*fps))>1e-6 or start+r['seconds']>length+.01:
            raise ValueError('Unsupported timebase '+k)
        rows.append(dict(key=k,path=path,digest=source['digest'],fps=fps,start=start,seconds=r['seconds'],
                         fold=folds[k],original=r['crowd'],cohort=r['cohort']))
    if len(rows)!=68 or len({v['digest'] for v in rows})!=68:
        raise ValueError('Control population')
    return sorted(rows,key=lambda r:(r['fold'],r['seconds'],r['key']))


def indices(r):
    fps=r['fps']
    first=round(r['start']*fps)
    stop=r['seconds']*fps
    # At both 25 and 30 fps, the 15 Hz sampling grid contains .2 and .4 exactly.
    for j in range(math.ceil(r['seconds']*15)):
        frame=math.ceil(j*fps/15-1e-8)
        if frame<stop-1e-7:
            yield first+frame,j%6==3


def states(fold):
    paths=[cp.vm.am.mc.DEST/f'fold{fold}.pt',cp.bm.watch.forecast.ROOT/f'fold{fold}.pt']
    a,f=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    if f['train']!=a['refs']['train'] or f['dev']!=a['dev']:
        raise ValueError('Reference drift')
    return a,f,[sha256(p) for p in paths]


def vision():
    sf=cp.vm.am.sf
    cfg=read(sf.WEIGHTS/'preprocessor_config.json')
    return sf.session('vision'),*[np.array(cfg['image_'+k],np.float32) for k in ('mean','std')]


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows=schedule()
    models=[states(i) for i in range(5)]
    locked=cp.vm.mon.ec.ctl.cpu.p
    excluded={r['content_sha256'] for r in locked.load_locked(locked.LOCKED) if r['split']=='test'}
    write_json(OUT/'plan.json',dict(rows=rows,shift=.2,models=[m[2] for m in models],
        script=sha256(__file__),policy=sha256(pp.__file__),primary='delayed',all_alarms=True))
    encoder=vision()
    for i,r in enumerate(rows):
        k=r['key']
        a,f,_=models[r['fold']]
        if k in set(f['train']+f['dev'])|set(f['used']) or r['digest'] in excluded or sha256(r['path'])!=r['digest']:
            raise ValueError('Excluded or changed source '+k)
        target=OUT/(k+'.json')
        if target.exists():
            continue
        monitor=cp.bm.Monitor(f,a)
        scene=fc.SceneChangeGuard()
        guard=fc.SceneChangeGuard()
        sample=dict(indices(r))
        trace=[]
        for n,frame in fc.view.frames(r['path'],list(sample)):
            scene.update(frame)
            if not sample[n]:
                continue
            guard.update(frame)
            t=n/r['fps']
            code=cp.vm.am.encode(frame,*encoder)
            x=monitor.step(t,torch.from_numpy(code),scene.cuts)
            trace.append(dict(t=t,n=n,scene=scene.cuts,cut=guard.cuts,actor=x['actor_warning'],
                              watch=x['alarm'],appearance=x['appearance'],margin=x['margin']))
        if len(trace)!=sum(sample.values()):
            raise ValueError('Short trace')
        write_json(target,trace)
        print(i+1,k,len(trace),sum(x['actor'] or x['watch'] for x in trace),flush=True)


if __name__=='__main__':
    run()
