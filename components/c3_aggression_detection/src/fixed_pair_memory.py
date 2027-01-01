"""Source-diverse retrieval of pre-action pair trajectories. Development only."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from collections import Counter
import numpy as np
from src import dyad_features as df, dyad_supervision as sup, audit_caviar_pair_tracking as audit
from src.foundation_io import sha256, write_json

OUT=Path('outputs/fixed_pair_memory_v1')
BASE=Path('data/caviar_pilot_v1')
CACHE=Path('outputs/caviar_pose_s_coverage_v1/comparison.json')
XML={**audit.XML,'Meet_WalkTogether1':'mwt1gt.xml','Meet_WalkTogether2':'mwt2gt.xml'}
# Exclude every feature requiring pose, including wrist change.
COLS=list(range(7))+list(range(16,29))


class Memory:
    def __init__(self,data):
        self.keys=sorted(data)
        if len(self.keys)<5:
            raise ValueError('Need five distinct sequences')
        rows=[r for k in self.keys for r in data[k]['rows']]
        x=np.array([r['x'][COLS] for r in rows])
        self.scale=x.std(axis=0).clip(.08)
        self.x=x/self.scale
        self.y=np.array([r['kind']=='physical' for r in rows])
        self.offsets=np.cumsum([0]+[len(data[k]['rows']) for k in self.keys])
        if min(np.diff(self.offsets))<=0:
            raise ValueError('Empty reference sequence')

    def vote(self,x):
        delta=self.x-x[COLS]/self.scale
        d=np.einsum('ij,ij->i',delta,delta)
        ids=[a+np.argmin(d[a:b]) for a,b in zip(self.offsets,self.offsets[1:])]
        best=np.argsort(d[ids],kind='stable')[:5]
        return [self.keys[i] for i in best if self.y[ids[i]]]


def forecast(frames,model):
    prev={}
    trace=[]
    for f in frames:
        now={}
        for pair,(x,n) in f['pairs'].items():
            if not n:
                continue
            votes=model.vote(x)
            entry=dict(t=f['t'],votes=votes,boxes=[f['boxes'][i][:4].tolist() for i in pair],
                       pair=list(pair),alarm=len(votes)>=3 and pair in prev and
                       0<f['t']-prev[pair]<=.65)
            if len(votes)>=3:
                now[pair]=f['t']
            trace.append(entry)
        prev=now
    return trace


def summarize(trace,end):
    first=next((r for r in trace if r['alarm']),None)
    lead=round(end-first['t'],6) if first and end is not None else None
    status=('silent' if not first else 'control' if end is None else
            'premature' if lead>3 else 'late' if lead<1 else 'timely')
    return dict(status=status,lead=lead,first=first,peak=max((len(r['votes']) for r in trace),default=0))


def published(frame):
    boxes={}
    for obj in frame.findall('./objectlist/object'):
        b=obj.find('box')
        if b is None or (obj.findtext('appearance') or '').strip()=='disappear':
            continue
        x,y,w,h=[float(b.get(k)) for k in ('xc','yc','w','h')]
        boxes[obj.get('id')]=[x-w/2,y-h/2,x+w/2,y+h/2]
    return boxes


def tracked(samples):
    tr=df.Tracker()
    for t,segment,boxes in samples:
        rows=np.zeros((len(boxes),56))
        if len(boxes):
            rows[:,:4]=boxes
            rows[:,4]=1
        yield tr.step(t,segment,rows)


def assess(trace,end,gt,fighters,fps):
    result=summarize(trace,end)
    if end is None:
        return result
    linked=[]
    for r in trace:
        boxes=gt[round(r['t']*fps)]
        if all(i in boxes for i in fighters) and len(audit.best_unique_matches(
                [boxes[i] for i in fighters],r['boxes']))==2:
            linked.append(r)
    window=[r for r in linked if 1<=round(end-r['t'],6)<=3]
    result.update(target_ticks=len({r['t'] for r in window}),
                  target_peak=max((len(r['votes']) for r in window),default=0),
                  first_linked=result['first'] in linked)
    return result


def transfer(model):
    pilot=BASE/'audit.json'
    receipt=json.loads(CACHE.read_text())
    if receipt['manifest_sha256']!=sha256(pilot):
        raise ValueError('Wrong cache receipt')
    results={}
    for scene,item in zip(json.loads(pilot.read_text())['scenes'],receipt['scenes'],strict=True):
        name=scene['scenario']
        xml=BASE/'raw'/XML[name]
        cache=Path(item['cache_path'])
        if (name!=item['scenario'] or sha256(xml)!=scene['xml_sha256']
                or sha256(cache)!=item['cache_sha256']):
            raise ValueError('Input changed')
        z,_=audit.load_cache(cache)
        fps=scene['fps']
        end=scene.get('fight_state_onset_s')
        gt={int(f.get('number')):published(f) for f in ET.parse(xml).getroot().findall('frame')}
        samples={'publisher':[],'yolo':[]}
        for j,n in enumerate(z['frame_index']):
            t=int(n)/fps
            if end is not None and t>=end:
                break
            if (n-z['frame_index'][0])%round(.4*fps):
                continue
            a,b=z['frame_offsets'][j:j+2]
            samples['yolo'].append((t,int(z['segment_id'][j]),z['boxes'][a:b]))
            samples['publisher'].append((t,0,sorted(gt[int(n)].values())))
        traces={k:forecast(tracked(v),model) for k,v in samples.items()}
        fighters=audit.published_fighters(xml)[1] if end is not None else []
        results[name]={k:assess(v,end,gt,fighters,fps) for k,v in traces.items()}
        results[name]['ticks']=len(samples['yolo'])
        write_json(OUT/(name+'.json'),traces)
    return results


def run():
    write_json(OUT/'plan.json',dict(script=sha256(__file__),features=sha256(df.__file__),
               supervision=sha256(sup.__file__),cache=sha256(CACHE),ut=sha256(sup.inp.UT/'hashes.json'),
               workbook=sha256(sup.inp.iv.DATA/'labels.xls'),labels='activity starts only',
               votes='3/5 distinct UT sequences on two successive ticks of same pair'))
    data=sup.prepare()
    held={}
    for scene in sorted({v['scene'] for v in data.values()}):
        model=Memory({k:v for k,v in data.items() if v['scene']!=scene})
        for k,v in data.items():
            if k in model.keys:
                continue
            trace=forecast((f for f in v['frames'] if f['t']<v['first']),model)
            held[k]=summarize(trace,v['first'])
    fixed=transfer(Memory(data))
    write_json(OUT/'report.json',dict(ut=held,caviar=fixed))
    print(Counter(v['status'] for v in held.values()))
    for k,v in fixed.items():
        print(k,v['ticks'],[(a,b['status'],b.get('target_ticks'),b.get('target_peak'),b['peak'],b['lead'])
                            for a,b in v.items() if a!='ticks'])


if __name__=='__main__':
    run()
