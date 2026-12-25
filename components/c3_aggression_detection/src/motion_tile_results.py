"""Frame-time comparison and diagnostic box overlap, after training."""
from zipfile import ZipFile
import cv2
from src import motion_tiles as m
from src.actor_teacher import boxes
from src.transition_agreement import merge
from src.foundation_io import write_csv,sha256

read=m.read


def covers(xy,box):
    x,y=xy
    a,b,w,h=box
    dx=max(0,min((x+12)*20,a+w)-max(x*20,a))
    dy=max(0,min((y+12)*20,b+h)-max(y*20,b))
    return dx*dy>=.5*w*h


def localization(pos):
    refs=read(boxes.TIMEBASES)['timebases']
    expected=read(m.fc.d.OUT.parent/'redid_pair_annotation_audit_v1/results.json')['archives_sha256']
    names=['actions_bboxes.zip','person_bboxes.zip']
    if any(sha256(boxes.ROOT/f)!=expected[f] for f in names):
        raise ValueError('Box drift')
    report=[]
    with ZipFile(boxes.ROOT/names[0]) as act, ZipFile(boxes.ROOT/names[1]) as people:
        for r in pos:
            k=r['key']
            onset,_,a,_,b=min((v for v in boxes.rows(act,f'actions_annotations/{k}_act.txt',5)
                              if v[3]=='fight'),key=lambda v:int(v[0]))
            rate=refs[k]['fps_numerator']/refs[k]['fps_denominator']
            cap=cv2.VideoCapture(str(boxes.ROOT/(k+'.avi')))
            dims=(cap.get(3),cap.get(4))
            cap.release()
            if dims!=(640,360) or abs(int(onset)/rate-r['contact'])>1e-6:
                raise ValueError((dims,k))
            selected={int(t*rate+1e-7):xy for t,xy in zip(r['times'],r['xy'],strict=True) if 1<=r['contact']-t<=3}
            seen={f:{} for f in selected}
            for f,x,y,w,h,kind,who in boxes.rows(people,f'annotation/{k}_ann.txt',7):
                if kind=='person' and who in (a,b) and int(f) in seen and int(w)>0 and int(h)>0:
                    seen[int(f)][who]=tuple(map(int,[x,y,w,h]))
            pairs=[f for f,v in seen.items() if len(v)==2]
            def count(center):
                return sum(all(covers([10,3] if center else selected[f],p) for p in seen[f].values()) for f in pairs)
            report.append(dict(key=k,silent=r['silent'],tiles=len(selected),pair=len(pairs),motion=count(False),center=count(True)))
    write_csv(m.OUT/'coverage.csv',report)
    for pop in (report,[r for r in report if r['silent']]):
        print(len(pop),[(k,sum(r[k] for r in pop),sum(r[k]>0 for r in pop)) for k in ['tiles','pair','motion','center']])


def run():
    rows=read(m.OUT/'events.json')
    ref={r['key']:r for r in read(m.fc.d.OUT/'crossing/results.json')}
    durations={r['key']:r['seconds'] for r in read(m.prior.pc.OUT/'plan.json')['rows']}
    hours=sum(durations.values())/3600
    for r in rows:
        base=ref[r['key']]
        if r['contact']!=base['contact'] or r['assigned']!=(base['fold']==r['fold']):
            raise ValueError('Mismatch')
        r['V1']=base['V1']
        r['union']=merge(r['contrast'],r['tile'])
    pos=[r for r in rows if r['contact'] is not None]
    neg=[r for r in rows if r['contact'] is None]
    if len(set(r['key'] for r in pos))!=26 or len(pos)!=26 or len(neg)!=340 or any(
        {r['key'] for r in neg if r['fold']==i}!=set(durations) for i in range(5)):
        raise ValueError('Cohort')
    results=[]
    for name in ['V1','contrast','tile','union']:
        def status(r):
            return m.prior.cohort.classify(r['contact'],next(iter(r[name]),None))
        counts=[sum(len(r[name]) for r in neg if r['fold']==i) for i in range(5)]
        results.append(dict(model=name,**{s:sum(status(r)==s for r in pos) for s in ('timely','premature','late','no_precontact')},
          rescued=sum(r['silent'] and status(r)=='timely' for r in pos),
          assigned=sum(len(r[name]) for r in neg if r['assigned'])/hours,
          mean=sum(counts)/(5*hours) if name!='V1' else None,
          worst=max(counts)/hours if name!='V1' else None))
    write_csv(m.OUT/'summary.csv',results)
    print(results)
    localization(pos)


if __name__=='__main__':
    run()
