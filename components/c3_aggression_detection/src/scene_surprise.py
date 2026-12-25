"""Test an adaptive recent-camera baseline on frozen local motion scores."""
from collections import deque
import numpy as np
import torch
from src import local_contrast_trial as lc,ucf_motion_bank as ub
from src.foundation_io import sha256,write_csv,write_json

ROOT=lc.ROOT/'scene_history'
read=lc.read
METHODS=('relative','ready','surprise','persistent')


class Monitor:
    def __init__(self,level):
        self.level=level
        self.history=deque()
        self.last=None
        self.high=False

    def step(self,t,scene,value):
        if self.last is not None:
            if t<=self.last[0]:
                raise ValueError('Nonincreasing time')
            if scene!=self.last[1] or t-self.last[0]>.65:
                self.history.clear()
                self.high=False
        self.last=(t,scene)
        while self.history and self.history[0][0]<t-12:
            self.history.popleft()
        past=[v for u,v in self.history if t-u>=1.-1e-8]
        ready=len(past)>=5
        active=False
        if value is not None:
            if not np.isfinite(value):
                raise ValueError('Nonfinite score')
            if ready and value>self.level:
                med=float(np.median(past))
                scale=1.4826*np.median(np.abs(np.array(past)-med))
                active=bool(value>max(max(past),med+4*scale))
            self.history.append((t,value))
        sustained=active and self.high
        self.high=active
        return ready and value is not None,active,sustained


def replay(state,features,times,scenes,original):
    head=state['heads']['relative']
    ts,bank=features
    values=lc.d.score(torch.from_numpy(bank['relative']),head).tolist()
    if lc.d.alarms(ts,values,head['level'])!=original:
        raise ValueError('Frozen score mismatch')
    lookup=dict(zip(ts,values,strict=True))
    if set(lookup)-set(times):
        raise ValueError('Clock drift')
    monitor=Monitor(head['level'])
    alerts={k:[] for k in METHODS[1:]}
    ready_ticks=[]
    for t,s in zip(times,scenes,strict=True):
        value=lookup.get(t)
        ready,active,sustained=monitor.step(t,s,value)
        if ready:
            ready_ticks.append(t)
        for k,fire in zip(METHODS[1:],(ready and value>head['level'],active,sustained),strict=True):
            if fire and (not alerts[k] or t-alerts[k][-1]>=5-1e-9):
                alerts[k].append(t)
    return alerts,ready_ticks


def process(r,features,times,scenes,model):
    if r['key'] in model['train']+model['dev']:
        raise ValueError('Leakage')
    alerts,ready=replay(model,features,times,scenes,r['relative'])
    r.update(alerts)
    for k in METHODS:
        r['add_'+k]=lc.trial.union(r['crowd'],r[k])
    contact=r['contact']
    delay=.2 if 'onset' not in r else 0.
    r['history_target_ticks']=sum(1<=contact-t-delay<=3 for t in ready) if contact else None
    r['history_ticks']=len(ready)


def main():
    torch.set_num_threads(1)
    src=lc.ROOT/'events.json'
    external=lc.ROOT/'ucf/events.json'
    paths=[lc.ROOT/f'fold{i}.pt' for i in range(5)]
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),heads=[sha256(p) for p in paths],
        source=sha256(src),ucf=sha256(external),primary='surprise',secondary='persistent',
        past_seconds=[1,12],minimum_history=5,robust_sigma=4.,exploratory=True))
    models=[torch.load(p,weights_only=True,map_location='cpu') for p in paths]
    records=read(src)
    data=lc.load({r['key'] for r in records})
    sources=lc.fc.sources()
    dirs=[lc.trial.rp.det.OUT,lc.trial.dr.OLD.extra.ROOT,lc.trial.rp.ROOT]
    for r in records:
        k=r['key']
        times=sources[k]['times']
        folder=next(d for d in dirs if (d/(k+'.npz')).exists() and k in read(d/'hashes.json'))
        with np.load(folder/(k+'.npz')) as p,np.load(lc.fc.ROOT/(k+'.npz')) as f:
            scenes=list(zip(p['segment'][:len(times)].tolist(),f['segment'].tolist(),strict=True))
        process(r,data[k],times,scenes,models[r['fold']])
    names=['crowd',*METHODS,*['add_'+m for m in METHODS]]
    table=[lc.trial.first_hits(records,k) for k in names]
    write_json(ROOT/'events.json',records)
    write_csv(ROOT/'summary.csv',table)
    print('history coverage',sum(bool(r['history_target_ticks']) for r in records))
    print(table,flush=True)
    checks=read(ub.ROOT/'hashes.json')
    rows=read(external)
    for r in rows:
        path=ub.ROOT/(r['key']+'.npz')
        if sha256(path)!=checks[r['key']]:
            raise ValueError('Cache changed')
        r['contact']=r['onset']
        with np.load(path,allow_pickle=False) as z:
            times=z['times'].tolist()
            scenes=list(zip(z['segment'].tolist(),z['flow_scene'].tolist(),strict=True))
            process(r,lc.lf.extract(z,z,times),times,scenes,models[0])
    pos=[r for r in rows if r['contact'] is not None]
    neg=[r for r in rows if r['contact'] is None]
    assert len(pos)==4 and len(neg)==20
    stats=[]
    for name in names:
        leads=[r['contact']-r[name][0] for r in pos if r[name]]
        count=sum(len(r[name]) for r in neg)
        stats.append(dict(method=name,frame=sum(1<=l<=3 for l in leads),
            early=sum(l>3 for l in leads),late=sum(l<1 for l in leads),silent=4-len(leads),
            alarms=count,rate=count*3600/sum(r['seconds'] for r in neg)))
    write_json(ROOT/'ucf.json',rows)
    write_csv(ROOT/'ucf.csv',stats)
    print(stats)


if __name__=='__main__':
    main()
