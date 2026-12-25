"""Offline paired CPU replay. Anomaly boundaries are proxies only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
from src import crowd_player as cp, ucf_normal_pilot as pilot
from src.foundation_io import write_json,write_csv,sha256

vm=cp.vm
mon=vm.mon
ROOT=Path('outputs/ucf_fixed_transfer_20261224')
read=cp.bm.d.read
METHODS=('v1','plain','crowd','all')


def stream(path,player,head,encoder):
    policy=mon.ec.Predictor(*head)
    monitor=cp.bm.Monitor(player.f,player.a)
    memory=cp.old.om.em.Memory()
    guard=mon.SceneChangeGuard()
    gate=cp.old.om.Gate()
    confirmations={k:cp.cc.Confirm(k) for k in METHODS[1:]}
    ring=vm.Ring()
    with ThreadPoolExecutor(1) as worker:
        for step in mon.frames(path,ring.add):
            t,frame=step['t'],step['raw']
            if step['clip'] is not None:
                encoder.send(step['clip'])
            code=worker.submit(vm.am.encode,frame,player.vision,player.mean,player.std)
            guard.update(frame)
            boxes=mon.ec.det.observe(player.detector,frame)
            x=monitor.step(t,torch.from_numpy(code.result()),step['segment'])
            actor=x['actor_warning']
            entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
            stats=ring.stats(t) if actor else {}
            event=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],vm.veto.accept(actor,stats))
            warnings={k:g.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],event['warning'])
                      for k,g in confirmations.items()}
            vector=None if step['clip'] is None else encoder.receive()
            pred=policy.update(t,vector,step['segment'])
            yield dict(t=t,v1=pred['candidate'],people=len(boxes),actor=actor,watch=x['alarm'],
                       support=event['support'],appearance=x['appearance'],margin=x['margin'],**warnings)


def evaluate(item,trace):
    onset=item['onset']
    end=item['end']
    ts=[x['t'] for x in trace]
    if (not ts or ts[0]!=0 or not 0<end-ts[-1]<=.6 or
            any(not .39999<=b-a<=.6 for a,b in zip(ts,ts[1:]))):
        raise ValueError('Clock coverage')
    row=dict(key=item['key'],seconds=end,onset=onset,ticks=len(ts))
    for k in METHODS:
        warnings=[x['t'] for x in trace if x[k]]
        row[k]=warnings
    return row


def summarize(rows):
    pos=[r for r in rows if r['onset'] is not None]
    neg=[r for r in rows if r['onset'] is None]
    seconds=sum(r['seconds'] for r in neg)
    result=[]
    for k in METHODS:
        leads=[r['onset']-r[k][0] for r in pos if r[k]]
        count=sum(len(r[k]) for r in neg)
        result.append(dict(method=k,eligible=len(pos),timely=sum(1<=x<=3 for x in leads),
            premature=sum(x>3 for x in leads),late=sum(x<1 for x in leads),silent=len(pos)-len(leads),
            controls=len(neg),seconds=seconds,alarms=count,rate=count*3600/seconds if seconds else None))
    return result


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    items,excluded=pilot.roster()
    items=[r for r in items if r['role']=='eval']
    player=cp.Player(0)
    head=mon.ec.head(0)
    seen=set(head[1]['fit_ids']+head[1]['dev_ids'])
    if any(r['digest'] in player.excluded or r['key'] in seen for r in items):
        raise ValueError('Ineligible source')
    write_json(ROOT/'plan.json',dict(items=items,excluded=excluded,fold=0,code=sha256(__file__),
        actor=sha256(player.actor),forecast=sha256(player.forecast),policy=sha256(cp.cc.__file__),
        v1=sha256(mon.ec.ir.b.DEFAULT/'0/v1/experimental_head.pt'),timing='frame',proxy=True))
    results=[]
    with mon.Encoder(4) as encoder:
        for r in items:
            path=ROOT/(r['key']+'.json')
            if not path.exists():
                seq=stream(Path(r['video']),player,head,encoder)
                trace=[]
                try:
                    for x in seq:
                        if x['t']>=r['end']:
                            break
                        trace.append(x)
                finally:
                    seq.close()
                evaluate(r,trace)
                write_json(path,trace)
            row=evaluate(r,read(path))
            results.append(row)
            print(row,flush=True)
    table=summarize(results)
    write_json(ROOT/'results.json',results)
    write_csv(ROOT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    main()
