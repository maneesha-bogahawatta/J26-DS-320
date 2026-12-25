"""Fixed fold-0 playback, using matched observation lengths on XD. No tuning."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
from src import xd_external_inputs as xd, scene_delivery as delivery,crowd_player as cp
from src.foundation_io import sha256,write_json,write_csv

ROOT=Path('outputs/xd_pair_20261225')
read=delivery.read
METHODS=('crowd','ready','both')


def match(rows):
    if any(len({r[k] for r in rows})!=len(rows) for k in ('key','digest','group')):
        raise ValueError('Repeated source')
    normal=sorted([r for r in rows if r['onset'] is None],key=lambda x:x['digest'])
    fight=sorted([r for r in rows if r['onset'] is not None],key=lambda x:(-x['end'],x['digest']))
    result=[]
    for i,r in enumerate(fight):
        if r['onset']!=r['end'] or r['end']<3:
            raise ValueError('Invalid prefix')
        n=next((x for x in normal if x['end']>=r['end']),None)
        if n is None:
            raise ValueError('No matching exposure')
        normal.remove(n)
        result.extend([dict(x,pair=i,stop=r['end']) for x in (r,n)])
    return result


def stream(path,player,weights):
    vm=cp.vm
    motion=delivery.field.Stream(weights['full'])
    focus=delivery.lc.lf.State()
    head=weights['relative']
    history=delivery.study.Monitor(head['level'])
    monitor=cp.bm.Monitor(player.f,player.a)
    guard=vm.mon.SceneChangeGuard()
    memory=cp.old.om.em.Memory()
    gate=cp.old.om.Gate()
    confirm=cp.cc.Confirm()
    ring=vm.Ring()
    last=-float('inf')
    def ingest(i,fps,frame):
        ring.add(i,fps,frame)
        motion.add(i,fps,frame)
    with ThreadPoolExecutor(1) as pool:
        for step in vm.mon.frames(path,ingest):
            t,frame=step['t'],step['raw']
            code=pool.submit(vm.am.encode,frame,player.vision,player.mean,player.std)
            guard.update(frame)
            boxes=vm.mon.ec.det.observe(player.detector,frame)
            motion.score(t)
            v,valid,segment=motion.values[-1]
            scene=guard.cuts,segment
            features=focus.step(t,scene,v,valid,boxes,frame.shape[:2][::-1])
            value=None if features is None else delivery.lc.d.score(torch.from_numpy(features['relative'][None]),head).item()
            ok,_,_=history.step(t,scene,value)
            ready=bool(ok and value>head['level'] and t-last>=5-1e-9)
            if ready:
                last=t
            x=monitor.step(t,torch.from_numpy(code.result()),step['segment'])
            actor=x['actor_warning']
            entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
            clean=vm.veto.accept(actor,ring.stats(t) if actor else {})
            event=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],clean)
            alert=confirm.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],event['warning'])
            yield dict(t=t,frame=step['frame'],people=len(boxes),support=event['support'],
                actor=actor,watch=x['alarm'],crowd=alert,score=value,eligible=ok,ready=ready)


def evaluate(r,trace):
    end=r['stop']
    ts=[x['t'] for x in trace]
    if (not ts or ts[0]!=0 or not 0<end-ts[-1]<=.6 or
        any(abs(x['frame']/24-x['t'])>1e-8 for x in trace) or
        any(not .39999<=b-a<=.6 for a,b in zip(ts,ts[1:]))):
        raise ValueError('Exposure mismatch')
    row=dict(key=r['key'],pair=r['pair'],seconds=end,positive=r['onset'] is not None,ticks=len(ts))
    for name in METHODS[:2]:
        row[name]=[x['t'] for x in trace if x[name]]
    row['both']=delivery.lc.trial.union(row['crowd'],row['ready'])
    for name in ('support','eligible','actor','watch'):
        row[name]=sum(x[name] for x in trace if 1<=end-x['t']<=3)
    return row


def summary(rows):
    pos=[r for r in rows if r['positive']]
    neg=[r for r in rows if not r['positive']]
    if [(r['pair'],r['ticks'],r['seconds']) for r in pos]!=[(r['pair'],r['ticks'],r['seconds']) for r in neg]:
        raise ValueError('Unequal exposure')
    stats=[]
    for k in METHODS:
        first=[r['seconds']-r[k][0] for r in pos if r[k]]
        false=sum(len(r[k]) for r in neg)
        stats.append(dict(method=k,n=len(pos),timely=sum(1<=v<=3 for v in first),
            premature=sum(v>3 for v in first),late=sum(v<1 for v in first),silent=len(pos)-len(first),
            placebo=sum(bool(r[k]) and 1<=r['seconds']-r[k][0]<=3 for r in neg),
            alarms=false,rate=false*3600/sum(r['seconds'] for r in neg)))
    return stats


def main():
    cv2.setNumThreads(1)
    source=xd.OUT/'external.json'
    rows=match(read(source))
    if len(rows)!=44:
        raise ValueError('Cohort')
    labels=xd.annotation_frames(xd.DATA/'annotation/annotations.txt')
    player=cp.Player(0)
    fp=delivery.lc.ROOT/'fold0.pt'
    other=delivery.field.trial.ROOT/'fold0.pt'
    local=torch.load(fp,weights_only=True,map_location='cpu')
    full=torch.load(other,weights_only=True,map_location='cpu')
    weights=dict(relative=local['heads']['relative'],full=full['models']['full'])
    known=read(delivery.lc.fc.ROOT/'plan.json')['sources']
    excluded=player.excluded|{known[k] for k in local['train']+local['dev']}
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),roster=sha256(source),rows=rows,
        actor=sha256(player.actor),forecast=sha256(player.forecast),focus=sha256(fp),
        primary='crowd',secondary=['ready','both'],timing='frame clock segment proxy',fold=0))
    results=[]
    for r in rows:
        key=r['key']
        file=Path(r['video'])
        if r['digest'] in excluded or sha256(file)!=r['digest']:
            raise ValueError('Unexpected file')
        if r['onset'] is None:
            if xd.class_codes(file.stem)!={'A'} or file.stem in labels:
                raise ValueError('Unexpected normal')
        elif xd.class_codes(file.stem)!={'B1'} or labels[file.stem][0][0]/24!=r['onset']:
            raise ValueError('Unexpected onset')
        out=ROOT/(key+'.json')
        if not out.exists():
            trace=[]
            gen=stream(file,player,weights)
            try:
                for x in gen:
                    if x['t']>=r['stop']:
                        break
                    trace.append(x)
            finally:
                gen.close()
            evaluate(r,trace)
            write_json(out,trace)
        results.append(evaluate(r,read(out)))
        if len(results)%2==0:
            print(len(results)//2,results[-2]['ticks'],flush=True)
    table=summary(results)
    write_json(ROOT/'events.json',results)
    write_csv(ROOT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    main()
