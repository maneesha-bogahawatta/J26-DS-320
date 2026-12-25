"""Evaluate causal overlap recovery without using timing labels to trigger events."""
import csv
import cv2
import torch
from src import overlap_memory as om, support_audit as sa, entry_veto as veto, dance_challenge as dc
from src.foundation_io import sha256,write_json,write_csv
read=sa.read
ROOT=sa.ps.ROOT/'overlap'


def raw(src,alerts,model):
    if sha256(src['video'])!=src['digest']:
        raise ValueError('Source drift')
    cap=cv2.VideoCapture(str(src['video']))
    fps=cap.get(5)
    cap.release()
    ts=[t for t in src['times'] if t<=max(alerts)]
    ids=sa.det.sf.frame_numbers(ts,fps)
    lookup=dict(zip(ids,ts,strict=True))
    guard=sa.fc.SceneChangeGuard()
    for n,frame in sa.fc.view.frames(src['video'],ids):
        guard.update(frame)
        t=lookup[n]
        if any(0<=u-t<=2.00000001 for u in alerts):
            yield t,guard.cuts,sa.det.observe(model,frame),frame.shape[0]


def run_stream(seq,actor,watch,entry,clean):
    gate=om.Gate()
    alerts=[]
    seen=set()
    for t,c,b,_ in seq:
        seen.add(t)
        state=gate.step(t,c,b,t in actor,t in entry,t in watch,t in clean)
        if state['warning']:
            alerts.append(dict(t=t,**state))
    if not set(actor+watch)<=seen:
        raise ValueError('Missing observation')
    return alerts


def more(base,rows,model):
    for r in rows:
        k=r['video_id']
        with (base/k/'timeline.csv').open(encoding='utf-8-sig') as f:
            stream=list(csv.DictReader(f))
        actor,watch,entry,clean=[ [float(x['t']) for x in stream if x[field]==value]
                for field,value in [('actor','True'),('watch','True'),('transition','True'),('burst','False')]]
        events=[]
        if actor or watch:
            src=dict(video=r['video'],digest=r['content_sha256'],times=[float(x['t']) for x in stream])
            seq=list(raw(src,actor+watch,model))
            # A rejected motion burst must not consume a cooldown. Score all possible recoveries.
            evidence=om.Evidence()
            needed=[t for t,c,b,_ in seq if evidence.step(t,c,b)[1] and t in actor and t not in entry]
            flow=veto.b.extract(src['video'],src['digest'],0.,needed)
            clean.extend(t for t in needed if veto.accept(True,veto.b.evidence(flow[t])))
            events=run_stream(seq,actor,watch,entry,clean)
        yield dict(key=k,events=events,seconds=r['duration'])


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    archive=sa.ps.ROOT/'results.json'
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),gate=sha256(om.__file__),
              source=sha256(archive),posthoc=True,history=2,delay=.2,trigger='overlap then continuous singleton'))
    bank={r['key']:r for r in read(veto.b.ROOT/'records.json')}
    prior=read(archive)
    extra={r['key'] for r in prior if r['cohort']=='extra'}
    sources=sa.fc.sources()
    detector=sa.det.detector()
    results=[]
    for r in prior:
        k=r['key']
        z=bank[k]
        actor,watch=z['actor'],next(x['watch'] for x in read(sa.ps.u.ROOT/'results.json') if x['key']==k)
        seq=[]
        if actor or watch:
            seq=list(om.em.tr.cached(k,extra) if r['cohort'] in ('main','extra','fight')
                     else raw(sources[k],actor+watch,detector))
        entry=[x['t'] for x in z['info'] if x['transition']]
        clean=[x['t'] for x in z['info'] if veto.accept(True,x['stats'])]
        ev=run_stream(seq,actor,watch,entry,clean)
        ref=run_stream(seq,actor,watch,entry,set(clean)&set(entry))
        if [x['t'] for x in ref]!=r['visible']:
            raise ValueError('Replay drift '+k)
        results.append(dict(**r,events=ev,overlap=[x['t'] for x in ev]))
    write_json(ROOT/'results.json',results)
    pos=[r for r in results if r['cohort']=='fight']
    neg=[r for r in results if r['cohort'] in ('main','extra','fresh')]
    if (len(pos),len(neg))!=(26,68):
        raise ValueError('Cohort')
    table=[]
    for m in ('fast_watch','visible','overlap'):
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        false=sum(len(r[m]) for r in neg)
        table.append(dict(method=m,frame=sum(1<=x<=3 for x in leads),hits200=sum(1.2<=x<=3.2 for x in leads),
              early=sum(x>3.2 for x in leads),silent=26-len(leads),late=sum(x<1.2 for x in leads),
              alarms=false,rate=false*3600/sum(r['seconds'] for r in neg),
              extra19=sum(len(r[m]) for r in results if r['cohort']=='actor_only')))
    write_csv(ROOT/'comparison.csv',table)
    print(table,flush=True)
    print([(r['key'],r['overlap']) for r in results if r['overlap']!=r['visible']],flush=True)
    add=list(more(sa.ctrl.root,read(sa.ctrl.root/'plan.json')['rows'],detector))
    dancing=[]
    for item in read(dc.ROOT/'plan.json')['rows']:
        k=item['key']
        dancing.append(dict(**read(dc.ROOT/(k+'.json')),video=str(dc.fetch.ROOT/(k+'.avi'))))
    dance=list(more(dc.ROOT,dancing,detector))
    for name,rows in [('ubi',add),('dance',dance)]:
        write_json(ROOT/(name+'.json'),rows)
        print(name,len(rows),sum(len(r['events']) for r in rows),sum(r['seconds'] for r in rows))


if __name__=='__main__':
    run()
