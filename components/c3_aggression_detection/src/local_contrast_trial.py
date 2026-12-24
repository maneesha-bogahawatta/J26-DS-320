"""Fit source-separated first-crossing heads on focused optical flow."""
import numpy as np
import torch
from src import local_contrast_flow as lf,pair_rank_trial as trial
from src.foundation_io import sha256,write_json,write_csv

fc=lf.fc
d=fc.d
read=trial.read
ROOT=fc.ROOT/'focused'


def load(keys):
    sources=fc.sources()
    dirs=[trial.rp.det.OUT,trial.dr.OLD.extra.ROOT,trial.rp.ROOT]
    hashes={p:read(p/'hashes.json') for p in dirs+[fc.ROOT]}
    result={}
    for k in sorted(keys):
        bank=next(p for p in dirs if k in hashes[p])
        paths=[p/(k+'.npz') for p in (bank,fc.ROOT)]
        for p in paths:
            if sha256(p)!=hashes[p.parent][k]:
                raise ValueError('Cache changed '+k)
        with np.load(paths[0],allow_pickle=False) as pose,np.load(paths[1],allow_pickle=False) as flow:
            r=sources[k]
            if str(flow['digest'])!=r['digest']:
                raise ValueError('Source drift')
            try:
                result[k]=lf.extract(pose,flow,r['times'])
            except ValueError as exc:
                raise ValueError(k) from exc
    return result


def fit(data,contact,train,dev):
    labels={k:(torch.tensor(data[k][0],dtype=torch.double),contact.get(k)) for k in train+dev}
    usable=[]
    for k in train:
        ts,c=labels[k]
        if len(ts) and (c is None or d.masks(ts,c,d.MODES['delayed'])[1].any(1).all()):
            usable.append(k)
    positive=[k for k in usable if k in contact]
    if len(positive)<2 or len(positive)==len(usable):
        raise ValueError('Insufficient data')
    heads={}
    for mode in lf.MODES:
        bank={k:torch.from_numpy(data[k][1][mode]) for k in train+dev}
        head=d.fit(bank,labels,usable,d.MODES['delayed'],d.crossing_loss)
        head['level']=max(d.score(bank[k],head).max().item() for k in dev if k not in contact and len(bank[k]))
        heads[mode]=head
    return dict(positive=positive,usable=usable,train=train,dev=dev,heads=heads)


def predict(data,state):
    times,features=data
    return {m:d.alarms(times,d.score(torch.from_numpy(features[m]),h).tolist(),h['level'])
            for m,h in state['heads'].items()}


def main():
    torch.set_num_threads(1)
    source=trial.ROOT/'events.json'
    rows=read(source)
    folds=[read(trial.ROOT/f'fold{i}.json') for i in range(5)]
    keys={r['key'] for r in rows}
    contact={r['key']:r['contact'] for r in rows if r['contact'] is not None}
    for f in folds:
        keys.update(f['train']+f['dev'])
    data=load(keys)
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),features=sha256(lf.__file__),
        roster=sha256(source),fit=sha256(d.__file__),primary='relative',delay=.2,
        calibration='development negative maximum per head',posthoc=True,
        folds=[sha256(trial.ROOT/f'fold{i}.json') for i in range(5)]))
    for i,f in enumerate(folds):
        train,dev=f['train'],f['dev']
        held=[r for r in rows if r['fold']==i]
        if set(train)&set(dev) or set(train+dev)&{r['key'] for r in held}:
            raise ValueError('Source overlap')
        model=fit(data,contact,train,dev)
        path=ROOT/f'fold{i}.pt'
        if not path.exists():
            torch.save(model,path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        if (state['train']!=train or state['dev']!=dev or any(
                not torch.equal(torch.as_tensor(v,dtype=torch.double),torch.as_tensor(state['heads'][m][k],dtype=torch.double))
                for m,h in model['heads'].items() for k,v in h.items())):
            raise ValueError('Model drift')
        print(i,len(state['positive']),len(state['usable']),flush=True)
        for row in held:
            obs=data[row['key']]
            c=row['contact']
            if c is not None and any(t>=c for t in obs[0]):
                raise ValueError('Post-contact access')
            row['coverage']=sum(1.2<=c-t<=3.2 for t in obs[0]) if c is not None else None
            row['usable_ticks']=len(obs[0])
            row.update(predict(obs,state))
            row['joint']=trial.union(row['relative'],row['crowd'])
    table=[trial.first_hits(rows,k) for k in ('V1','crowd',*lf.MODES,'joint')]
    write_json(ROOT/'events.json',rows)
    write_csv(ROOT/'summary.csv',table)
    print('coverage',sum(bool(r['coverage']) for r in rows),sum(r['coverage'] or 0 for r in rows))
    print(table)


if __name__=='__main__':
    main()
