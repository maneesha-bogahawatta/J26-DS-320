"""Retrospective observability audit. Never import this into prediction or fitting."""
from collections import Counter
from zipfile import ZipFile

import numpy as np

from src import audit_redid_pair_annotations as pub, semantic_frames as sf
from src import approach_geometry as geo, approach_inputs as src
from src.interval_transfer import raw
from src.foundation_io import write_json,write_csv,sha256


def publisher(acts,persons,r,clock):
    k=r['key']
    actions=pub.rows(acts,'actions_annotations/'+k+'_act.txt',5)
    fights=sorted([x for x in actions if x[3]=='fight'],key=lambda x:int(x[0]))
    t,_,a,_,b=fights[0]
    fps=clock[k]['fps_numerator']/clock[k]['fps_denominator']
    if abs(int(t)/fps-r['end'])>1e-6 or a==b:
        raise ValueError('Contact drift')
    boxes={}
    for frame,x,y,w,h,kind,who in pub.rows(persons,'annotation/'+k+'_ann.txt',7):
        if kind=='person' and who in {a,b} and int(frame)<int(t):
            boxes.setdefault(int(frame),{})[who]=np.array([x,y,w,h],dtype=float)
    idx=sf.frame_numbers(r['times'],fps)
    target=[j for j,s in enumerate(r['times']) if 1<=r['end']-s<=3]
    return idx,target,[boxes.get(int(i),{}) for i in idx]


def overlap(box,detection):
    xy=box[:2]
    hi=xy+box[2:]
    area=np.maximum(0,np.minimum(hi,detection[2:4])-np.maximum(xy,detection[:2])).prod()
    return area/max(1.,box[2:].prod()+(detection[2:4]-detection[:2]).prod()-area)


def matches(people,obs):
    # Correspondence on one frame only. Require two different detections.
    eligible=[x for x in obs if len(geo.people([x]))]
    alternatives=[{i for i,d in enumerate(eligible) if overlap(box,d)>=.5}
                  for box in people.values()]
    return (any(alternatives),len(alternatives)==2 and all(alternatives) and len(set.union(*alternatives))>=2)


def run():
    clock=raw.read(pub.TIMEBASES)['timebases']
    rows=[r for r in raw.read(sf.ROOT/'frames.json') if r['label']['contact_s'] is not None]
    if len(rows)!=26:
        raise ValueError('Incomplete roster')
    ready=all((src.OUT/(r['key']+'.npz')).is_file() for r in rows)
    summary=Counter()
    detail=[]
    with ZipFile(pub.ROOT/'actions_bboxes.zip') as acts, ZipFile(pub.ROOT/'person_bboxes.zip') as persons:
        for r in rows:
            key=r['key']
            idx,target,people=publisher(acts,persons,r,clock)
            record=dict(source=key,target_decisions=len(target))
            counts=[len(people[j]) for j in target]
            record.update(either=sum(c>=1 for c in counts),both=counts.count(2),
                          pair_history=sum(j>=1 and len(people[j])==len(people[j-1])==2 for j in target))
            if ready:
                with np.load(src.OUT/(key+'.npz'),allow_pickle=False) as data:
                    if (not np.array_equal(idx,data['idx']) or str(data['digest'])!=r['digest']
                        or str(data['weights'])!=src.SHA):
                        raise ValueError('Detection mismatch')
                    geom=geo.trace(data)
                    obs=data['observed']
                    offsets=data['offsets']
                    paired=[matches(people[j],obs[offsets[j]:offsets[j+1]]) for j in target]
                    record.update(located_one=sum(p[0] for p in paired),located_both=sum(p[1] for p in paired))
                    for name in ('person','pair','continued','linked_pair','ttc','loom'):
                        record[name]=int((geom[target,geo.COLUMNS.index(name)]>0).sum())
            detail.append(record)
            summary.update({k:int(v>0) for k,v in record.items() if k!='source'})
    name='visibility' if ready else 'publisher'
    counts={k:int(sum(r[k] for r in detail)) for k in summary}
    write_csv(src.OUT/(name+'.csv'),detail)
    write_json(src.OUT/(name+'.json'),dict(oracle_diagnostic_only=True,records=26,
               decisions=counts,any_in_target=dict(summary),code=sha256(__file__)))
    print(name,counts,dict(summary))


if __name__=='__main__':
    run()
