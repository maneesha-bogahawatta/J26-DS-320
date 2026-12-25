"""Sparse exact control replay. Pose work is needed only around visual triggers."""
from types import SimpleNamespace
import numpy as np
import cv2
import torch
from src import phase_controls as pc
from src.foundation_io import write_json,write_csv,sha256

cp=pc.cp
pp=pc.pp
OUT=pc.OUT/'alarms'


def needed(seq):
    # Memory expires after 5s, overlap after 2s, confirmation after one tick.
    targets=[i for i,x in enumerate(seq) if x['actor'] or x['watch']]
    return {j for i in targets for j in range(max(0,i-14),min(len(seq),i+2))}


def primary(seq,boxes,flow):
    entry=cp.old.om.em.Memory()
    gate=cp.old.om.Gate()
    confirm=cp.cc.Confirm()
    events=[]
    for i,row in enumerate(seq):
        t,c=row['t'],row['cut']
        b=boxes.get(i,np.empty((0,56)))
        actor=row['actor']
        spatial=bool(entry.step(t,c,b,False,actor))
        stats=cp.vm.veto.b.evidence(flow[t]) if actor else {}
        a=gate.step(t,c,b,actor,spatial,row['watch'],cp.vm.veto.accept(actor,stats))
        if confirm.step(t,c,len(b),row['appearance'],row['margin'],a['warning']):
            events.append(t)
    return events


def replay(r,seq,detector,encoder,head):
    ids={seq[i]['n']:i for i in needed(seq)}
    boxes={ids[n]:cp.vm.mon.ec.det.observe(detector,im)
           for n,im in pc.fc.view.frames(r['path'],list(ids))} if ids else {}
    if set(boxes)!=set(ids.values()):
        raise ValueError('Missing pose frame')
    flow=cp.vm.veto.b.extract(r['path'],r['digest'],r['start'],[x['t'] for x in seq if x['actor']])
    base=primary(seq,boxes,flow)
    alarms=[]
    if base:
        model,mean,std=encoder
        offset=pp.Offset(SimpleNamespace(a=head,vision=model,mean=mean,std=std))
        gate=pp.Decision()
        idx=cp.vm.am.sf.frame_numbers([x['t']-.2 for x in seq],r['fps'])
        if idx[0]!=round(r['start']*r['fps']):
            raise ValueError('Offset outside recording')
        for row,(n,frame) in zip(seq,pc.fc.view.frames(r['path'],idx),strict=True):
            t=row['t']
            v=offset.step(n/r['fps'],frame)
            scene=(row['scene'],row['cut'],v['scene'])
            if gate.step(t,scene,t in base,pp.pc.support(v)):
                alarms.append(t)
    return dict(key=r['key'],seconds=r['seconds'],original=r['original'],shifted=base,delayed=alarms,
                ticks=len(seq),poses=len(boxes),actor=sum(x['actor'] for x in seq),watch=sum(x['watch'] for x in seq))


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    plan=pc.read(pc.OUT/'plan.json')
    models=[pc.states(i) for i in range(5)]
    if plan['models']!=[m[2] for m in models] or plan['script']!=sha256(pc.__file__) or plan['policy']!=sha256(pp.__file__):
        raise ValueError('Plan changed')
    write_json(OUT/'plan.json',dict(inputs=sha256(pc.OUT/'plan.json'),code=sha256(__file__)))
    detector=cp.vm.mon.ec.det.detector()
    encoder=pc.vision()
    results=[]
    for r in plan['rows']:
        k=r['key']
        path=pc.OUT/(k+'.json')
        if not path.exists():
            continue
        seq=pc.read(path)
        if [x['n'] for x in seq]!=[n for n,flag in pc.indices(r) if flag] or sha256(r['path'])!=r['digest']:
            raise ValueError('Frame or source drift')
        target=OUT/(k+'.json')
        if not target.exists():
            result=replay(r,seq,detector,encoder,models[r['fold']][0])
            write_json(target,dict(sha=sha256(path),result=result))
            if result['shifted']:
                print(result,flush=True)
        item=pc.read(target)
        if item['sha']!=sha256(path):
            raise ValueError('Trace drift')
        results.append(item['result'])
    print('Completed controls',len(results),flush=True)
    if len(results)!=68:
        return
    seconds=sum(r['seconds'] for r in results)
    summary=[]
    for mode in ['original','shifted','delayed']:
        n=sum(len(r[mode]) for r in results)
        summary.append(dict(mode=mode,seconds=seconds,alarms=n,rate=3600*n/seconds,
                            sources=sum(bool(r[mode]) for r in results)))
    write_csv(OUT/'summary.csv',summary)
    write_json(OUT/'events.json',results)
    print(summary)


if __name__=='__main__':
    run()
