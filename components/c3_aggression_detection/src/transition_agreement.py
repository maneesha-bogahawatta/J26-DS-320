"""Fold-local source peak calibration with concurrent matched motion evidence."""
import csv
import numpy as np
import torch
from src import transition_rescue as tr
from src.foundation_io import sha256,write_json,write_csv

OUT=tr.OUT/'agreement'
read=tr.read


def limit(peaks):
    values=torch.tensor(peaks,dtype=torch.double)
    if len(peaks)<10 or not torch.isfinite(values).all():
        raise ValueError('Calibration')
    return torch.quantile(values,.9).item()


def merge(*groups):
    ticks=sorted(t for group in groups for t in group)
    return tr.alarms([1]*len(ticks),ticks,0)


def motion(x,reset,h):
    starts=torch.where(reset)[0].tolist()+[len(x)]
    q=torch.cat([tr.n.inputs(x[i:j]) for i,j in zip(starts,starts[1:])])
    return (q@torch.tensor(h['w'],dtype=q.dtype))>h['b']


def run():
    torch.set_num_threads(1)
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    events=read(tr.OUT/'events.json')
    with (tr.n.OUT/'shift/scores.csv').open() as f:
        shift=list(csv.DictReader(f))
    if read(tr.OUT/'plan.json')['code']!=sha256(tr.__file__):
        raise ValueError('Implementation mismatch')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),cutoff='90th percentile of normal source maxima',
        agreement='expanded margin positive at current tick',comparison='assigned shift first proposal only',
        experimental=True))
    cache={}
    hashes=read(tr.pc.fc.ROOT/'hashes.json')
    for k,(x,times) in bank.items():
        path=tr.pc.fc.ROOT/(k+'.npz')
        if sha256(path)!=hashes[k]:
            raise ValueError('Scene mismatch')
        with np.load(path) as z:
            cache[k]=tr.features(x,z['segment'].tolist(),times)
    rows=[]
    for i in range(5):
        head=read(tr.OUT/f'fold{i}.json')
        other=read(tr.n.OUT/f'fold{i}.json')
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        if train!=head['train'] or train!=other['train'] or dev!=head['dev']:
            raise ValueError('Split mismatch')
        w=torch.tensor(head['weights'],dtype=torch.double)
        peaks={k:tr.scores(cache[k],w).max().item() for k in train+dev if labels[k] is None}
        for k,digest in read(tr.n.ns.OUT/'receipt.json').items():
            p=tr.n.ns.OUT/(k+'.npz')
            if k not in train or sha256(p)!=digest:
                raise ValueError('Training mismatch')
            with np.load(p) as z:
                for v in z.values():
                    a=tr.features(torch.from_numpy(v),[0]*len(v),np.arange(len(v))*.4)
                    peaks[k]=max(peaks[k],tr.scores(a,w).max().item())
        level=limit(list(peaks.values()))
        write_json(OUT/f'fold{i}.json',dict(peaks=peaks,level=level))
        for r in events:
            if r['fold']!=i:
                continue
            k,c=r['key'],r['contact']
            if k in train+dev or (c is not None and k not in held):
                raise ValueError('Contamination')
            x,times=bank[k]
            value=tr.scores(cache[k],w)
            support=motion(x,cache[k][2],other['heads']['expanded'])
            new=tr.alarms(torch.where(support,value,-torch.inf).tolist(),times,level)
            row=dict(r,agreement=new,combined=merge(r['contrast'],new))
            if r['assigned']:
                added=[c-float(v['lead']) if c is not None else float(v['proposal'])
                       for v in shift if v['key']==k and int(v['fold'])==i and float(v['expanded'])>0]
                row['two_clocks']=merge(r['contrast'],added)
            rows.append(row)
    write_json(OUT/'events.json',rows)
    hours=sum(r['seconds'] for r in read(tr.pc.OUT/'plan.json')['rows'])/3600
    results=[]
    for name in ['contrast','two_clocks','agreement','combined']:
        sample=[r for r in rows if name in r]
        pos=[r for r in sample if r['contact'] is not None]
        neg=[r for r in sample if r['contact'] is None]
        if len(pos)!=26 or len(neg)!=(68 if name=='two_clocks' else 340):
            raise ValueError('Coverage')
        def status(r):
            return tr.cohort.classify(r['contact'],next(iter(r[name]),None))
        counts=[sum(len(r[name]) for r in neg if r['fold']==i) for i in range(5)]
        results.append(dict(model=name,**{s:sum(status(r)==s for r in pos) for s in ('timely','premature','late','no_precontact')},
             rescued=sum(r['silent'] and status(r)=='timely' for r in pos),
             assigned=sum(len(r[name]) for r in neg if r['assigned'])/hours,
             mean=sum(counts)/(5*hours) if len(neg)==340 else None,
             worst=max(counts)/hours if len(neg)==340 else None))
    write_csv(OUT/'summary.csv',results)
    print(results)


if __name__=='__main__':
    run()
