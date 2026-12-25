"""Fold-local similarity to pre-contact person histories. Research only."""
from collections import deque
import numpy as np
import torch
from src import entry_transition as tr, bout_union as u
from src.foundation_io import sha256,write_json,write_csv

ROOT=u.ROOT/'person_support'
read=u.read


class History:
    def __init__(self):
        self.q=deque()

    def step(self,t,scene,boxes,h):
        if self.q:
            last,prev,*_=self.q[-1]
            if t<=last:
                raise ValueError('Clock regression')
            if t-last>.6 or scene!=prev:
                self.q.clear()
        while self.q and t-self.q[0][0]>2.0+1e-8:
            self.q.popleft()
        height=max((float(b[3]-b[1])/h for b in boxes),default=0.)
        self.q.append((t,scene,len(boxes),height))
        visible=[v for _,_,n,v in self.q if n]
        pair=sum(n>=2 for _,_,n,_ in self.q)
        if len(visible)<2:
            return None
        return np.array([np.log(np.median(visible)+1e-6),len(visible)/len(self.q),
                         pair/len(self.q),np.log((visible[-1]+1e-6)/(visible[0]+1e-6))])


def score(model,x):
    if x is None:
        return 0.
    delta=(np.asarray(model['bank'])-x)/np.asarray(model['scale'])
    return float(np.mean(np.exp(-.5*np.mean(delta**2,axis=1))))


def build(bank):
    x=np.stack(bank)
    return dict(bank=x.tolist(),scale=np.maximum(np.std(x,axis=0),.1).tolist())


def fit(samples):
    if len(samples)<4:
        raise ValueError('Insufficient reference')
    bank=[np.median(x,axis=0) for x in samples.values()]
    model=build(bank)
    # Score each source without its own reference. Use the median of per-source
    # median target scores as a fixed typicality cutoff, not a probability.
    quality=[]
    for i,values in enumerate(samples.values()):
        held=build(bank[:i]+bank[i+1:])
        quality.append(float(np.median([score(held,v) for v in values])))
    model.update(level=float(np.median(quality)),used=list(samples))
    return model


def replay(seq,proposals,model,wait):
    pending=None
    previous=None
    alarms=[]
    for t,scene,x in seq:
        if previous is None or scene!=previous[1] or t-previous[0]>.6:
            pending=None
        previous=t,scene
        if t in proposals:
            pending=t
        if pending is not None and t-pending<=wait+1e-9 and score(model,x)>=model['level']:
            if not alarms or t-alarms[-1]>=5-1e-9:
                alarms.append(t)
            pending=None
    return alarms


def main():
    src=u.ROOT/'results.json'
    write_json(ROOT/'plan.json',dict(source=sha256(src),code=sha256(__file__),
        primary='supported',secondary=['defer','visible'],minimum_ticks=2,
        wait=2,delay=.2,posthoc=True,default_changed=False))
    records=read(src)
    contacts={r['key']:r['contact'] for r in records if r['cohort']=='fight'}
    extra={r['key'] for r in records if r['cohort']=='extra'}
    streams={}
    for r in records:
        k=r['key']
        if k not in contacts and not r['fast_watch']:
            continue
        hist=History()
        seq=[(t,c,hist.step(t,c,b,h)) for t,c,b,h in tr.cached(k,extra)]
        if not set(r['fast_watch'])<={s[0] for s in seq}:
            raise ValueError('Missing observation')
        streams[k]=seq
    out=[]
    for i in range(5):
        ck=torch.load(u.bout_watch.forecast.ROOT/f'fold{i}.pt',weights_only=True,map_location='cpu')
        samples={}
        for k in ck['train']:
            if k in contacts:
                vals=[x for t,_,x in streams[k] if x is not None and 1.2<=contacts[k]-t<=3.2]
                if vals:
                    samples[k]=vals
        model=fit(samples)
        write_json(ROOT/f'fold{i}.json',model)
        for r in records:
            if r['fold']!=i:
                continue
            k=r['key']
            if k in ck['train']+ck['dev']:
                raise ValueError('Overlap')
            row={n:r[n] for n in ('key','contact','cohort','seconds','fast_watch','fold')}
            seq=streams.get(k,[])
            alarms=r['fast_watch']
            row['visible']=[t for t,_,x in seq if t in alarms and x is not None]
            row['supported']=replay(seq,alarms,model,0.)
            row['defer']=replay(seq,alarms,model,2.)
            row['evidence']=[dict(t=t,x=x.tolist() if x is not None else None,
                                  score=score(model,x),cutoff=model['level']) for t,_,x in seq if t in alarms]
            out.append(row)
    pos=[r for r in out if r['cohort']=='fight']
    neg=[r for r in out if r['cohort'] in ('main','fresh','extra')]
    if (len(pos),len(neg),len(set(r['key'] for r in out)))!=(26,68,113):
        raise ValueError('Roster drift')
    summary=[]
    for name in ('fast_watch','visible','supported','defer'):
        leads=[r['contact']-r[name][0] for r in pos if r[name]]
        n=sum(len(r[name]) for r in neg)
        summary.append(dict(method=name,raw=sum(1<=v<=3 for v in leads),
            hits200=sum(1.2<=v<=3.2 for v in leads),premature=sum(v>3.2 for v in leads),
            late=sum(v<1.2 for v in leads),silent=26-len(leads),alarms=n,
            rate=n*3600/sum(r['seconds'] for r in neg)))
    write_json(ROOT/'results.json',out)
    write_csv(ROOT/'summary.csv',summary)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    main()
