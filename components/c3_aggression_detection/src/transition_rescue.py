"""Source-balanced temporal ranking with online hard-negative mining in training only."""
import csv
from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
from src import normal_contrast as n, fast_paced_cohort as cohort
from src.foundation_io import write_json,write_csv,sha256

fit=n.fit
pc=n.ns.pc
read=pc.read
OUT=n.OUT/'transition'


def features(x,scene,times):
    if len(x)!=len(times) or len(scene)!=len(x) or not torch.isfinite(x).all():
        raise ValueError('Invalid features')
    x=F.normalize(x.double())
    j=torch.arange(len(x))
    gaps=torch.diff(torch.tensor(times,dtype=torch.double))
    if (gaps<=0).any() or not torch.isfinite(gaps).all():
        raise ValueError('Clock')
    reset=torch.tensor([True]+[a!=b or gap>.6 for a,b,gap in zip(scene,scene[1:],gaps.tolist())])
    start=torch.where(reset,j,0).cummax(0).values
    # Recent two frames, prior two and up to four background frames.
    def mean(a,b):
        idx=torch.maximum(j[:,None]-torch.arange(a,b),start[:,None])
        return x[idx].mean(1)
    now,prior,early=mean(0,2),mean(2,4),mean(4,8)
    z=F.normalize(torch.cat([now-early,now-prior,prior-early],1))
    valid=j-start>=4
    return z*valid[:,None],valid,reset


def train(positives,negatives):
    # Each positive video gets one vote. Its own early prefix is a rival
    # alongside confusing examples from normal training recordings.
    pos=torch.stack([p for p,_ in positives])
    w=pos.mean(0)
    eye=torch.eye(len(pos),dtype=pos.dtype)
    for _ in range(4):
        hard=torch.stack([q[(q@w).argmax()] for q in negatives])
        normal=hard[(hard@w).topk(3).indices].mean(0)
        pairs=[]
        for p,early in positives:
            rival=normal if not len(early) else .5*(normal+early[(early@w).argmax()])
            pairs.append(p-rival)
        delta=torch.stack(pairs)
        w=delta.T@torch.linalg.solve(delta@delta.T+eye,torch.ones(len(pos),dtype=pos.dtype))
    return w


def scores(data,w):
    z,valid,reset=data
    raw=z@w
    active=valid & valid.roll(1) & ~reset
    return torch.where(active,torch.minimum(raw,raw.roll(1)),-torch.inf)


def alarms(values,times,level):
    out=[]
    for t,v in zip(times,values,strict=True):
        if v>level and (not out or t-out[-1]>=5-1e-9):
            out.append(t)
    return out


def run():
    torch.set_num_threads(1)
    plan,_,bank,labels=fit.prepare()
    bank.update(fit.d.backgrounds())
    controls=read(pc.OUT/'plan.json')['rows']
    fights=[r for r in read(pc.pp.pc.OUT/'recount.json')['rows'] if r['contact'] is not None]
    hours=sum(r['seconds'] for r in controls)/3600
    if len(controls)!=68 or len(fights)!=26:
        raise ValueError('Roster')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),rounds=4,history=8,level='max normal train and dev',
        modes=['contrast','transition','union'],first=True,cooldown=5,exploratory=True))
    with (n.OUT/'scores.csv').open() as f:
        previous=list(csv.DictReader(f))
    cache={}
    hashes=read(pc.fc.ROOT/'hashes.json')
    for k,(x,times) in bank.items():
        path=pc.fc.ROOT/(k+'.npz')
        if sha256(path)!=hashes[k]:
            raise ValueError('Scene mismatch '+k)
        with np.load(path) as z:
            cache[k]=features(x,z['segment'].tolist(),times)
    extras={}
    for k,h in read(n.ns.OUT/'receipt.json').items():
        path=n.ns.OUT/(k+'.npz')
        if sha256(path)!=h:
            raise ValueError('Normal hash')
        with np.load(path) as z:
            extras[k]=[features(torch.from_numpy(v),[0]*len(v),np.arange(len(v))*.4) for v in z.values()]
    results=[]
    for i in range(5):
        train_ids,dev,held=fit.d.dt.partitions(plan,i)
        if (train_ids!=pc.states(i)[1]['train'] or set(extras)-set(train_ids)
            or set(train_ids)&set(dev+held) or {r['key'] for r in controls}&set(train_ids+dev)):
            raise ValueError('Leakage')
        pos=[]
        negatives=[]
        normal=[]
        for k in train_ids+dev:
            if labels[k] is None:
                parts=[cache[k]]+extras.get(k,[])
                normal.extend(parts)
                if k in train_ids:
                    negatives.append(torch.cat([z[v] for z,v,_ in parts]))
            elif k in train_ids:
                z,valid,_=cache[k]
                lead=labels[k]-torch.tensor(bank[k][1],dtype=torch.double)
                target=valid&(lead>=1.2)&(lead<=3.2)
                if target.any():
                    pos.append((z[target].mean(0),z[valid&(lead>4.2)]))
        w=train(pos,negatives)
        cutoff=max(float(scores(data,w).max()) for data in normal)
        write_json(OUT/f'fold{i}.json',dict(weights=w.tolist(),level=cutoff,train=train_ids,dev=dev,
                    positives=len(pos),negatives=len(negatives)))
        for r in fights+controls:
            k=r['key']
            contact=r.get('contact')
            if contact is not None and r['fold']!=i:
                continue
            if contact is not None and (k not in held or abs(labels[k]-contact)>1e-6 or max(bank[k][1])>=contact):
                raise ValueError('Fight split')
            times=bank[k][1]
            values=scores(cache[k],w)
            new=alarms(values.tolist(),times,cutoff)
            old=[float(v['alert']) for v in previous if v['key']==k and int(v['fold'])==i and float(v['expanded'])>0]
            merged=sorted(old+new)
            union=alarms([1]*len(merged),merged,0)
            info=dict(key=k,fold=i,contact=contact,assigned=r['fold']==i,contrast=old,transition=new,union=union)
            if contact is not None:
                target=[j for j,t in enumerate(times) if 1<=contact-t<=3]
                info.update(silent=not r['base'],eligible=sum(bool(torch.isfinite(values[j])) for j in target),
                            above=sum(bool(values[j]>cutoff) for j in target))
            results.append(info)
    write_json(OUT/'events.json',results)
    table=[]
    for name in ('contrast','transition','union'):
        hits=[r for r in results if r['contact'] is not None]
        if len(hits)!=26 or len(results)!=366:
            raise ValueError('Coverage')
        def status(r):
            return cohort.classify(r['contact'],next(iter(r[name]),None))
        counts=[sum(len(r[name]) for r in results if r['contact'] is None and r['fold']==i) for i in range(5)]
        table.append(dict(model=name,**{s:sum(status(r)==s for r in hits) for s in ('timely','premature','late','no_precontact')},
             rescued=sum(r['silent'] and status(r)=='timely' for r in hits),counts=counts,
             mean=sum(counts)/(5*hours),worst=max(counts)/hours))
    write_csv(OUT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    run()
