"""Continuous weak-control replay, reusing archived raw fold-0 proposal bits."""
import csv
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from src import fast_controls as fast, single_pass_player as s
from src.foundation_io import sha256,write_json,write_csv

OUT=s.rec.OUT/'long_controls'
read=s.rec.read


def roster(player):
    plan=read(fast.root/'plan.json')
    lock=fast.d.mem.tr.ind.ec.ctl.cpu.p
    locked={r['video_id']:r for r in lock.load_locked(lock.LOCKED)}
    known=s.old.m.fc.sources()
    prior={r['digest'] for r in known.values()}
    groups={locked[k]['leakage_group'] for k in known if k in locked}
    if (plan['actor']!=player.hashes['actor'] or plan['forecast']!=player.hashes['forecast']
        or plan['script']!=sha256(fast.vm.__file__) or plan['watch']!=sha256(s.cp.bm.__file__)
        or plan['policy']!=sha256(s.cp.bm.watch.__file__) or plan['fold']!=0):
        raise ValueError('Prior model drift')
    result=[]
    for r in plan['rows']:
        k,d=r['video_id'],r['content_sha256']
        ref=locked[k]
        if (k in known or d in prior or ref['leakage_group'] in groups or d in player.primary.excluded
            or ref['split']!='val' or ref['content_sha256']!=d or not k.startswith('n_')
            or r['onset'] is not None or sha256(r['video'])!=d):
            raise ValueError(('Overlap or wrong split',k,ref['split']))
        groups.add(ref['leakage_group'])
        prior.add(d)
        folder=fast.root/k
        checked=fast.audit(r,folder,plan)
        result.append(dict(r,timeline=sha256(folder/'timeline.csv'),ticks=checked['ticks']))
    if len(result)!=10 or sum(r['ticks'] for r in result)!=24667:
        raise ValueError('Incomplete archived roster')
    return result


def schedule(rows):
    # Even a rejected candidate can affect later cooldowns.
    candidates=[i for i,q in enumerate(rows) if q['actor']=='True' or q['watch']=='True']
    pose=set()
    rgb=set()
    for j in candidates:
        pose.update(range(max(0,j-14),min(len(rows),j+2)))
        rgb.update(range(max(0,j-50),min(len(rows),j+15)))
    return pose,rgb


def replay(r,player):
    k=r['video_id']
    path=fast.root/k/'timeline.csv'
    if sha256(path)!=r['timeline']:
        raise ValueError('Changed archive')
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    pose,rgb=schedule(rows)
    p=player.primary
    w,b,_=player.head
    flow=s.tile.Stream()
    history=s.rec.History()
    guard=s.vm.mon.SceneChangeGuard()
    ring=s.vm.Ring()
    memory=s.cp.old.om.em.Memory()
    gate=s.cp.old.om.Gate()
    confirm=s.cp.cc.Confirm()
    policy=s.c.Decision()
    offset=s.c.Offset(p)
    monitor=s.vm.am.Monitor(p.a)
    def observe(i,fps,image):
        flow.observe(i,fps,image)
        ring.add(i,fps,image)
    timeline=[]
    for j,(step,saved) in enumerate(zip(s.vm.mon.frames(Path(r['video']),observe),rows,strict=True)):
        t,index,image=step['t'],step['frame'],step['raw']
        if float(saved['t'])!=t or index!=int(saved['frame']):
            raise ValueError('Clock mismatch')
        actor=saved['actor']=='True'
        watch=saved['watch']=='True'
        guard.update(image)
        boxes=s.vm.mon.ec.det.observe(p.detector,image) if j in pose else np.empty((0,56))
        entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
        if actor and entry!=(saved['transition']=='True'):
            raise ValueError(('Spatial decision drift',k,t))
        stats=ring.stats(t) if actor else {}
        if saved['burst'] and str(bool(stats['burst']))!=saved['burst']:
            raise ValueError('Burst drift')
        base=gate.step(t,guard.cuts,boxes,actor,entry,watch,s.vm.veto.accept(actor,stats))
        appearance=margin=0.
        support=False
        if j in rgb:
            code=s.vm.am.encode(image,p.vision,p.mean,p.std)
            obs=monitor.update(t,torch.from_numpy(code),step['segment'])
            appearance,margin=obs['smoothed'],obs['motion_margin']
            if t>=.2:
                old=s.offset_id(index,ring.fps)
                check=offset.step(old/ring.fps,dict(flow.frames)[old])
                support=s.c.pc.support(check)
                # After 13 frames the visual projections use the exact history.
                # At a candidate and beyond, 37 EMA updates bound warm-start error.
                if (actor or watch or confirm.pending or policy.pending is not None) and j>=50:
                    if min(abs(appearance-.5),abs(check['appearance']-.5))<=2**-36:
                        raise ValueError('Ambiguous smoothing boundary')
        elif base['warning'] or confirm.pending or (policy.pending is not None and t-policy.pending<=5):
            raise ValueError('Incomplete RGB support')
        proposal=confirm.step(t,guard.cuts,len(boxes),appearance,margin,base['warning'])
        score=s.c.margin(monitor.history,w,b) if proposal else None
        scene=(step['segment'],guard.cuts,offset.scene.cuts if t>=.2 else None)
        alert=policy.step(t,scene,score is not None and score>0,support)
        sample=flow.step(index)
        evidence=history.step(t,flow.guard.cuts,sample[0][0] if sample else None)
        value=reverse=static=None
        novel=bool(evidence and evidence['novel'])
        motion=False
        if sample:
            a=sample[0]
            value,reverse,static=s.old.m.predict(player.nets,torch.cat([a,s.tile.order.reverse(a),s.tile.order.repeat(a)])).tolist()
            motion=novel and value>player.level and max(reverse,static)<=0
        timeline.append(dict(t=t,actor=actor,watch=watch,proposal=proposal,margin=score,contrast=alert,
               score=value,reverse=reverse,static=static,novel=novel,motion=motion,rgb=j in rgb,pose=j in pose))
        if (j+1)%1000==0:
            print(k,j+1,len(rows),flush=True)
    return timeline


def summarize(trace,duration):
    ticks=[float(q['t']) for q in trace]
    if not ticks or ticks[0]!=0 or any(not .39999<=b-a<=.6 for a,b in zip(ticks,ticks[1:])) or not 0<duration-ticks[-1]<=.6:
        raise ValueError('Exposure')
    alarms={}
    for key in ('motion','contrast'):
        alarms[key]=[float(q['t']) for q in trace if q[key]=='True']
    return dict(ticks=len(trace),seconds=duration,combined=s.rec.merge(alarms['contrast'],alarms['motion']),
                **{k:s.rec.merge(v) for k,v in alarms.items()},
                **{k:sum(q[k]=='True' for q in trace) for k in ('actor','watch','proposal','rgb','pose')})


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    player=s.Player(0)
    records=roster(player)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),hashes=player.hashes,rows=records,
        fold=0,weak=True,primary='full duration combined alarm rate',cooldown=5,threshold=player.level))
    results=[]
    for r in records:
        k=r['video_id']
        path=OUT/(k+'.csv')
        receipt=OUT/(k+'.json')
        if not receipt.exists():
            write_csv(path,replay(r,player))
            write_json(receipt,dict(trace=sha256(path),source=r['content_sha256'],plan=sha256(OUT/'plan.json')))
        if read(receipt)!=dict(trace=sha256(path),source=r['content_sha256'],plan=sha256(OUT/'plan.json')):
            raise ValueError('Receipt drift')
        with path.open(encoding='utf-8-sig') as f:
            q=summarize(list(csv.DictReader(f)),r['duration'])
        if q['ticks']!=r['ticks']:
            raise ValueError('Short timeline')
        results.append(dict(key=k,**q))
        print(k,q,flush=True)
    hours=sum(r['seconds'] for r in results)/3600
    count=sum(len(r['combined']) for r in results)
    stats=dict(hours=hours,alarms=count,rate=count/hours,ticks=sum(r['ticks'] for r in results))
    write_json(OUT/'summary.json',dict(rows=results,**stats))
    print(stats)


if __name__=='__main__':
    run()
