"""Offline only. Measure how much of each publisher box survives CLIP's center crop."""
from zipfile import ZipFile
from src import delivery_train as d
from src.actor_teacher import boxes
from src.foundation_io import sha256,write_csv


def fraction(x,w):
    if w<=0:
        raise ValueError('Invalid box')
    return max(0,min(x+w,500)-max(x,140))/w


def run():
    tb=d.read(boxes.TIMEBASES)['timebases']
    records=d.read(d.OUT/'crossing/results.json')
    files=['actions_bboxes.zip','person_bboxes.zip']
    expected=d.read(d.OUT.parent/'redid_pair_annotation_audit_v1/results.json')['archives_sha256']
    if any(sha256(boxes.ROOT/f)!=expected[f] for f in files):
        raise ValueError('Annotation drift')
    rows=[]
    with ZipFile(boxes.ROOT/files[0]) as actions, ZipFile(boxes.ROOT/files[1]) as persons:
        for r in records:
            if r['cohort']!='fight':
                continue
            k=r['key']
            onset,_,a,_,b=min((v for v in boxes.rows(actions,f'actions_annotations/{k}_act.txt',5)
                               if v[3]=='fight'),key=lambda v:int(v[0]))
            fps=tb[k]['fps_numerator']/tb[k]['fps_denominator']
            if abs(int(onset)/fps-r['contact'])>1e-6 or a==b:
                raise ValueError(k)
            ids=[int(t*fps+1e-7) for t in r['times'] if 1<=r['contact']-t-.2<=3]
            people={i:{} for i in ids}
            for f,x,y,w,h,kind,who in boxes.rows(persons,f'annotation/{k}_ann.txt',7):
                if kind=='person' and who in (a,b) and int(f) in people:
                    people[int(f)][who]=fraction(int(x),int(w))
            pair=[min(v.values()) for v in people.values() if len(v)==2]
            rows.append(dict(key=k,samples=len(ids),pair=len(pair),half=sum(z>=.5 for z in pair),
                             full=sum(z==1 for z in pair),one_or_more=sum(bool(v) for v in people.values())))
    write_csv(d.OUT/'crop.csv',rows)
    for key in ('samples','pair','half','full','one_or_more'):
        print(key,sum(r[key] for r in rows),sum(r[key]>0 for r in rows))


if __name__=='__main__':
    run()
