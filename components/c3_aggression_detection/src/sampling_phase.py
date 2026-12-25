"""Shift the first decision by half a 400 ms tick. Keep original video timestamps."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
from src import crowd_paced as study
from src.foundation_io import sha256,write_json,write_csv

cp=study.cp
vm=cp.vm
OUT=Path('outputs/phase_shift_20261225')


def due(t,last):
    return t>=.2-1e-9 and t-last>=.4-1e-8


def shifted(path,ring):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps=cap.get(5)
        if not cap.isOpened() or not 8<=fps<=240:
            raise ValueError('Input clock')
        scene=vm.mon.SceneChangeGuard()
        last=-float('inf')
        sample=0.
        for i in range(int(cap.get(7))):
            ok,frame=cap.read()
            if not ok:
                raise ValueError('Truncated video')
            ring.add(i,fps,frame)
            t=i/fps
            if t+1e-9>=sample:
                while sample<=t+1e-9:
                    sample+=1./15.
                scene.update(frame)
                if due(t,last):
                    last=t
                    yield t,scene.cuts,frame
    finally:
        cap.release()


def decisions(player,path,pool,worker):
    if sha256(path) in player.excluded:
        raise ValueError('Excluded source')
    monitor=cp.bm.Monitor(player.f,player.a)
    memory=cp.old.om.em.Memory()
    guard=vm.mon.SceneChangeGuard()
    gate=cp.old.om.Gate()
    confirm=cp.cc.Confirm()
    ring=vm.Ring()
    for t,scene,frame in shifted(path,ring):
        code=worker.submit(vm.am.encode,frame,player.vision,player.mean,player.std)
        guard.update(frame)
        boxes=vm.mon.ec.det.observe(player.detector,frame)
        x=monitor.step(t,torch.from_numpy(code.result()),scene)
        actor=x['actor_warning']
        entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
        stats=ring.stats(t,pool,{}) if actor else {}
        event=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],vm.veto.accept(actor,stats))
        alert=confirm.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],event['warning'])
        yield dict(t=t,people=len(boxes),appearance=x['appearance'],margin=x['margin'],warning=alert)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    schedule=study.prior.schedule()
    original={r['key']:r['crowd'] for r in study.read(cp.cc.ROOT/'results.json')}
    write_json(OUT/'plan.json',dict(records=schedule,shift=.2,script=sha256(__file__),player=sha256(cp.__file__),
                                   policy=sha256(cp.cc.__file__),clock='frame only',endpoint='first precontact'))
    rows=[]
    player=None
    with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(1) as worker:
        for item in schedule:
            k=item['key']
            contact=item['contact']
            p=OUT/(k+'.json')
            if not p.exists():
                if player is None or player.fold!=item['fold']:
                    player=cp.Player(item['fold'])
                if sha256(player.actor)!=item['actor'] or sha256(player.forecast)!=item['forecast']:
                    raise ValueError('Checkpoint drift')
                trace=[]
                for row in decisions(player,Path(item['video']),pool,worker):
                    if row['t']>=contact:
                        break
                    trace.append(row)
                    if row['warning']:
                        break
                else:
                    raise ValueError('Incomplete coverage')
                write_json(p,trace)
            trace=study.read(p)
            if not .19999<=trace[0]['t']<=.3 or any(not .39999<=b['t']-a['t']<=.6 for a,b in zip(trace,trace[1:])):
                raise ValueError('Timing drift')
            alarm=trace[-1]['t'] if trace[-1]['warning'] else None
            before=next(iter(original[k]),None)
            rows.append(dict(key=k,contact=contact,original=before,shifted=alarm,
                             base=study.prior.classify(contact,before),status=study.prior.classify(contact,alarm)))
            print(k,rows[-1]['base'],rows[-1]['status'],flush=True)
    write_csv(OUT/'events.csv',rows)
    stats=dict(original=dict(Counter(r['base'] for r in rows)),shifted=dict(Counter(r['status'] for r in rows)),
               stable=sum(r['base']==r['status']=='timely' for r in rows))
    write_json(OUT/'summary.json',stats)
    print(stats)


if __name__=='__main__':
    run()
