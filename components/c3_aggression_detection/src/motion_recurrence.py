"""Fixed causal recurrence check for local flow and contrast alerts."""
from collections import deque
import csv
import math
import numpy as np
import torch
from src import motion_tiles as m
from src.foundation_io import sha256,write_csv,write_json
from src.transition_agreement import merge

OUT=m.OUT/'recurrence'
read=m.read


class History:
    def __init__(self):
        self.last=None
        self.bank=deque()

    def step(self,t,scene,tile):
        if not math.isfinite(t) or (self.last and t<=self.last[0]):
            raise ValueError('Clock')
        if self.last and (scene!=self.last[1] or t-self.last[0]>.6):
            self.bank.clear()
        self.last=t,scene
        while self.bank and t-self.bank[0][0]>8+1e-8:
            self.bank.popleft()
        if tile is None:
            return None
        if tile.shape!=(9,12,12) or not torch.isfinite(tile).all():
            raise ValueError('Bad tile')
        energy=float(tile[2::3].mean())
        # Preserve vector directions and coarse spatial layout. Avoid overlap with query.
        q=tile.reshape(9,3,4,3,4).mean((2,4)).flatten()
        q=q/q.norm().clamp_min(1e-8)
        past=[(e,v) for u,e,v in self.bank if t-u>=1.2-1e-8]
        self.bank.append((t,energy,q))
        if len(past)<3:
            return dict(count=len(past),energy=energy,reference=None,similarity=None,novel=False)
        ref=float(np.quantile([e for e,v in past],.75))
        sim=float((torch.stack([v for e,v in past])@q).max())
        return dict(count=len(past),energy=energy,reference=ref,similarity=sim,novel=energy>ref and sim<.8)


def histories(data):
    sources=m.fc.sources()
    for k,(tiles,times,_,_) in data.items():
        x=dict(zip(times.tolist(),tiles,strict=True))
        state=History()
        with np.load(m.fc.ROOT/(k+'.npz')) as z:
            seg=z['segment']
        yield k,{t:state.step(t,int(s),x.get(t)) for t,s in zip(sources[k]['times'],seg,strict=True)}


def evaluate(events,names):
    neg=[r for r in events if r['contact'] is None]
    pos=[r for r in events if r['contact'] is not None]
    durations={r['key']:r['seconds'] for r in read(m.prior.pc.OUT/'plan.json')['rows']}
    hours=sum(durations.values())/3600
    if (len(pos)!=26 or len({r['key'] for r in pos})!=26 or len(neg)!=340 or len(durations)!=68
        or any({r['key'] for r in neg if r['fold']==i}!=set(durations) for i in range(5))):
        raise ValueError('Population')
    results=[]
    for name in names:
        def status(r):
            return m.prior.cohort.classify(r['contact'],next(iter(r[name]),None))
        counts=[sum(len(r[name]) for r in neg if r['fold']==i) for i in range(5)]
        results.append(dict(model=name,**{s:sum(status(r)==s for r in pos) for s in ('timely','premature','late','no_precontact')},
            counts=counts,assigned=sum(len(r[name]) for r in neg if r['assigned'])/hours,
            mean=sum(counts)/(5*hours),worst=max(counts)/hours))
    return results


def run():
    torch.set_num_threads(1)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),exploratory=True,primary='motion_only_guard',
        comparison='guard_both_when_observed',history=8,exclude=1.2,minimum=3,quantile=.75,cosine=.8,
        inputs={p.name:sha256(p) for p in [m.OUT/'events.json',m.OUT/'counterfactuals.csv',m.OUT/'background/levels.json']}))
    data=m.load()
    lookup=dict(histories(data))
    levels=read(m.OUT/'background/levels.json')
    with (m.OUT/'counterfactuals.csv').open() as f:
        points=list(csv.DictReader(f))
    events=[]
    audit=[]
    for r in read(m.OUT/'events.json'):
        k,i=r['key'],r['fold']
        candidates=[float(v['t']) for v in points if v['key']==k and int(v['fold'])==i
             and float(v['score'])>levels[i] and max(float(v['repeat']),float(v['reverse']))<=0]
        accepted=[]
        contrast=[]
        for branch,ticks in [('motion',candidates),('contrast',r['contrast'])]:
            for t in ticks:
                x=lookup[k][t]
                if branch=='motion' and x is None:
                    raise ValueError('Missing motion')
                keep=x['novel'] if x else False
                if branch=='contrast' and (x is None or x['count']<3):
                    keep=True
                if keep:
                    (accepted if branch=='motion' else contrast).append(t)
                audit.append(dict(key=k,fold=i,branch=branch,t=t,keep=keep,
                    **(x or dict(count=0,energy=None,reference=None,similarity=None,novel=None))))
        row={a:r[a] for a in ('key','fold','contact','assigned','contrast')}
        row.update(original=merge(r['contrast'],candidates),motion_only_guard=merge(r['contrast'],accepted),
                   guard_both_when_observed=merge(contrast,accepted))
        events.append(row)
    results=evaluate(events,['contrast','original','motion_only_guard','guard_both_when_observed'])
    if results[1]['counts']!=[2,5,5,3,3] or results[1]['timely']!=5:
        raise ValueError('Original drift')
    write_json(OUT/'events.json',events)
    write_csv(OUT/'audit.csv',audit)
    write_csv(OUT/'results.csv',results)
    print(results)


if __name__=='__main__':
    run()
