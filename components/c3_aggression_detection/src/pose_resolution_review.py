"""Publisher pair matching on identical clocks and observed joints only."""
from zipfile import ZipFile
from itertools import combinations
import numpy as np
from src import pose_resolution_pilot as pilot, dyad_audit as audit, motion_recurrence as rec
from src.foundation_io import write_csv,write_json,sha256,read_csv

OUT,read,det=pilot.OUT,pilot.read,pilot.det
oracle=audit.oracle


def visible(row):
    joints=row[5:].reshape(17,3)[:,2]>=.4
    return bool(joints[5:7].all() and joints[7:9].any() and joints[9:11].any())


def inspect(frame,labels,choice):
    boxes=frame['boxes']
    pairs=list(combinations(boxes,2))
    linked=[p for p,(_,age) in frame['pairs'].items() if age]
    good=[p for p in linked if audit.correct(frame,p,labels)]
    return dict(people=len(boxes),any_link=bool(linked),both=len(labels)==2,
                detected=any(audit.correct(frame,p,labels) for p in pairs),
                linked=bool(good),upper=any(all(visible(boxes[i]) for i in p) for p in good),
                selected=audit.correct(frame,choice,labels))


def frames(z,sl,t,segments):
    off=z['offsets']
    x=z['observed']
    if len(off)!=len(z['idx'])+1 or off[0] or off[-1]!=len(x) or (np.diff(off)<0).any():
        raise ValueError('Invalid detections')
    tracker=audit.dr.dm.df.Tracker()
    return [tracker.step(a,b,x[off[i]:off[i+1]]) for i,a,b in
            zip(range(len(z['idx']))[sl],t,segments,strict=True)]


def run():
    head=audit.dr.model()
    hashes=read(OUT/'hashes.json')
    base=read(det.OUT/'hashes.json')
    plan=read(OUT/'plan.json')
    if plan['implementation']!=sha256(pilot.__file__) or plan['weight']!=det.SHA:
        raise ValueError('Pilot changed')
    events={r['key']:r for r in read(rec.OUT/'events.json') if r['contact'] is not None}
    prior={(r['source'],float(r['t'])):r for r in read_csv(audit.OUT/'targets.csv')}
    clock=read(oracle.pub.TIMEBASES)['timebases']
    rows=[]
    speed=[]
    with ZipFile(oracle.pub.ROOT/'actions_bboxes.zip') as acts,ZipFile(oracle.pub.ROOT/'person_bboxes.zip') as persons:
        for r in read(det.sf.ROOT/'frames.json'):
            k=r['key']
            if k not in events:
                continue
            ev=events[k]
            timely=rec.m.prior.cohort.classify(ev['contact'],next(iter(ev['motion_only_guard']),None))=='timely'
            idx,target,labels=oracle.publisher(acts,persons,r,clock)
            sl=pilot.target_slice(r)
            a,b=det.OUT/(k+'.npz'),OUT/(k+'.npz')
            if sha256(a)!=base[k] or sha256(b)!=hashes[k]:
                raise ValueError('Pose file changed')
            with np.load(a) as orig,np.load(b) as new:
                if str(new['source'])!=base[k] or not np.array_equal(orig['idx'],idx) or not np.array_equal(new['idx'],idx[sl]):
                    raise ValueError('Mismatched source')
                speed.extend(new['elapsed'].tolist())
                t,s=orig['times'][sl],orig['segment'][sl]
                for size,seq in [(640,frames(orig,sl,t,s)),(1280,frames(new,slice(None),t,s))]:
                    trace=audit.dr.dm.trace(seq,head)
                    for j in target:
                        f=seq[j-sl.start]
                        v=inspect(f,labels[j],trace[j-sl.start][1]['two_stage'][1])
                        reference=prior[k,f['t']]
                        if size==640 and any(v[m]!=(reference[n]=='True') for m,n in
                            [('both','annotated'),('linked','possible'),('any_link','any_link'),('selected','selected')]):
                            raise ValueError('Baseline mismatch')
                        rows.append(dict(key=k,t=f['t'],size=size,timely=timely,**v))
    if len(rows)!=254 or len(events)!=26:
        raise ValueError('Roster changed')
    results=[]
    for size in [640,1280]:
        for group in ['all','missed','timely']:
            sub=[r for r in rows if r['size']==size and (group=='all' or r['timely']==(group=='timely'))]
            counts={n:[sum(r[n] for r in sub),len({r['key'] for r in sub if r[n]})]
                    for n in ['both','any_link','detected','linked','upper','selected']}
            results.append(dict(size=size,group=group,ticks=len(sub),**counts))
    write_csv(OUT/'pairs.csv',rows)
    result=dict(results=results,samples=len(speed),seconds=np.percentile(speed,[50,95]).tolist(),script=sha256(__file__))
    write_json(OUT/'results.json',result)
    print(result)


if __name__=='__main__':
    run()
