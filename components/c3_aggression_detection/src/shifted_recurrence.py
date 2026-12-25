"""Half-tick challenge for the combined policy, including later alerts after a veto."""
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
from src import single_pass_player as s, phase_check as check, sampling_phase as shift
from src import phase_controls as pc, normal_shift as ns, fast_paced_cohort as cohort
from src.foundation_io import sha256,write_json,write_csv

OUT=s.rec.OUT/'half_tick'
read=s.rec.read


def motion(player,flow,history,index,t):
    sample=flow.step(index)
    obs=history.step(t,flow.guard.cuts,sample[0][0] if sample else None)
    if not sample:
        return None,False
    x=sample[0]
    score,reverse,static=s.old.m.predict(player.nets,torch.cat([x,s.tile.order.reverse(x),s.tile.order.repeat(x)])).tolist()
    return score,bool(obs['novel'] and score>player.level and max(reverse,static)<=0)


class Ring(s.vm.Ring):
    def __init__(self):
        super().__init__()
        self.flow=s.tile.Stream()

    def add(self,index,fps,frame):
        super().add(index,fps,frame)
        self.flow.observe(index,fps,frame)


def replay(r,player,expected):
    p=player.primary
    ring=Ring()
    history=s.rec.History()
    w,b,_=player.head
    confirm=s.cp.cc.Confirm()
    monitor=s.cp.bm.Monitor(p.f,p.a)
    guard=s.vm.mon.SceneChangeGuard()
    gate=s.cp.old.om.Gate()
    memory=s.cp.old.om.em.Memory()
    policy=s.c.Decision()
    secondary=s.c.Offset(p)
    trace=[]
    with ThreadPoolExecutor(2) as pool:
        for t,scene,image in shift.shifted(Path(r['video']),ring):
            if t>=r['contact']:
                break
            index=ring.flow.frames[-1][0]
            j=s.offset_id(index,ring.fps)
            other=pool.submit(secondary.step,j/ring.fps,dict(ring.flow.frames)[j])
            code=pool.submit(s.vm.am.encode,image,p.vision,p.mean,p.std)
            guard.update(image)
            boxes=s.vm.mon.ec.det.observe(p.detector,image)
            score,tile=motion(player,ring.flow,history,index,t)
            x=monitor.step(t,torch.from_numpy(code.result()),scene)
            actor=x['actor_warning']
            entry=bool(memory.step(t,guard.cuts,boxes,False,actor))
            stats=ring.stats(t) if actor else {}
            alert=gate.step(t,guard.cuts,boxes,actor,entry,x['alarm'],s.vm.veto.accept(actor,stats))
            proposal=confirm.step(t,guard.cuts,len(boxes),x['appearance'],x['margin'],alert['warning'])
            margin=s.c.margin(monitor.actor.history,w,b) if proposal else None
            offset=other.result()
            contrast=policy.step(t,(scene,guard.cuts,offset['scene']),margin is not None and margin>0,s.c.pc.support(offset))
            trace.append(dict(t=t,score=score,motion=tile,proposal=proposal,margin=margin,contrast=contrast))
    if [v['t'] for v in trace]!=expected:
        raise ValueError('Incomplete shifted prefix')
    return trace


def controls(r,player):
    k=r['key']
    src=pc.OUT/(k+'.json')
    old=read(pc.OUT/'alarms'/(k+'.json'))
    if old['sha']!=sha256(src):
        raise ValueError('Control proposal provenance')
    base=old['result']
    times=[n/r['fps'] for n,flag in pc.indices(r) if flag]
    if base['ticks']!=len(times) or len(base['shifted'])!=len(base['delayed']):
        raise ValueError('Control clock')
    # Existing offset confirmation is reusable only for a single proposal.
    if len(base['shifted'])>1:
        raise ValueError('Interacting proposals')
    contrast=[]
    if base['delayed']:
        with (ns.OUT/'scores.csv').open() as f:
            a,=[q for q in csv.DictReader(f) if q['key']==k and int(q['fold'])==r['fold']]
        if float(a['proposal'])!=base['shifted'][0]:
            raise ValueError('Proposal drift')
        if float(a['expanded'])>0:
            contrast=base['delayed']
    flow=s.tile.Stream()
    history=s.rec.History()
    fps=r['fps']
    wanted={round(t*fps) for t in times}
    lag=round(.125*fps)
    # Only the immediate lag interval is accessed by Stream.step.
    ids=sorted({i for n in wanted for i in range(n-lag,n+1)})
    trace=[]
    for i,im in pc.fc.view.frames(r['path'],ids):
        flow.observe(i,fps,im)
        if i in wanted:
            t=i/fps
            score,tile=motion(player,flow,history,i,t)
            trace.append(dict(t=t,score=score,motion=tile,contrast=t in contrast))
    if [v['t'] for v in trace]!=times:
        raise ValueError('Incomplete control')
    return trace


def summarize(trace):
    times=[v['t'] for v in trace]
    if not times or any(not .39999<=b-a<=.6 for a,b in zip(times,times[1:])):
        raise ValueError('Missing tick')
    return s.rec.merge([v['t'] for v in trace if v['motion']],[v['t'] for v in trace if v['contrast']])


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    roster=cohort.schedule()
    plan=read(pc.OUT/'plan.json')
    if plan['models']!=[pc.states(i)[2] for i in range(5)] or plan['script']!=sha256(pc.__file__):
        raise ValueError('Model drift')
    roster+=plan['rows']
    if len(roster)!=94 or len({r['digest'] for r in roster})!=94:
        raise ValueError('Population')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),sampler=sha256(shift.__file__),
        roster=roster,shift=.2,clock='frame',controls='assigned',exploratory=True,
        comparisons=['original','shifted','earliest of both']))
    original={r['key']:r for r in read(s.rec.OUT/'events.json') if r['assigned']}
    player=None
    results=[]
    for r in sorted(roster,key=lambda r:(r['fold'],'contact' not in r)):
        k,i=r['key'],r['fold']
        if player is None or player.fold!=i:
            player=s.Player(i)
        src=r.get('video',r.get('path'))
        if r['digest'] in player.primary.excluded or sha256(src)!=r['digest'] or original[k]['fold']!=i:
            raise ValueError('Excluded source '+k)
        path=OUT/(k+'.json')
        if not path.exists():
            if 'contact' in r:
                cap=cv2.VideoCapture(str(src))
                expected=check.clock(cap.get(5),r['contact'])
                cap.release()
                trace=replay(r,player,expected)
                archived=read(shift.OUT/(k+'.json'))
                if check.verify(expected,archived)!=next((v['t'] for v in trace if v['proposal']),None):
                    raise ValueError('Upstream drift '+k)
            else:
                trace=controls(r,player)
            write_json(path,dict(key=k,model=player.hashes,digest=r['digest'],trace=trace))
        record=read(path)
        if record['model']!=player.hashes or record['digest']!=r['digest']:
            raise ValueError('Model mismatch')
        events=summarize(record['trace'])
        before=original[k]['motion_only_guard']
        row=dict(key=k,fold=i,contact=r.get('contact'),seconds=r.get('seconds'),
                 original=before,shifted=events,earliest=s.rec.merge(before,events))
        results.append(row)
        print(len(results),k,before,events,flush=True)
    pos=[r for r in results if r['contact'] is not None]
    neg=[r for r in results if r['contact'] is None]
    hours=sum(r['seconds'] for r in neg)/3600
    summary=[]
    for mode in ('original','shifted','earliest'):
        counts=[cohort.classify(r['contact'],next(iter(r[mode]),None)) for r in pos]
        alarms=sum(len(r[mode]) for r in neg)
        summary.append(dict(mode=mode,**{q:counts.count(q) for q in ('timely','premature','late','no_precontact')},
                         alarms=alarms,hours=hours,rate=alarms/hours))
    write_json(OUT/'results.json',results)
    write_csv(OUT/'summary.csv',summary)
    print(summary)


if __name__=='__main__':
    run()
