"""Retrospective transfer of language-only supervision to causal video changes."""
import torch
from statistics import mean
from src import caption_bridge as cb, transition_rescue as tr, motion_recurrence as rec
from src import change_trial as cc
from src.foundation_io import sha256,write_json,read_csv

OUT=cb.OUT


def scores(seq,axes):
    # Combine the three most recent signed CLIP changes with weights 1,2,1.
    past,now,age=seq
    a,b=past.chunk(2,dim=1)
    v=now+2*b+a
    raw=(v/v.norm(dim=1,keepdim=True).clamp_min(.05))@axes.T
    if not torch.isfinite(raw).all():
        raise ValueError('Invalid feature')
    return torch.where((age>=4)[:,None],torch.minimum(raw,raw.roll(1,0)),-torch.inf)


def run():
    torch.set_num_threads(1)
    spec=tr.read(OUT/'axes.json')
    if spec['code']!=sha256(cb.__file__) or spec['uca']!=sha256(cb.SOURCE) or spec['weights']!=cb.old.HASHES:
        raise ValueError('Text model drift')
    names=list(spec['axes'])
    axes=torch.tensor(list(spec['axes'].values()),dtype=torch.double)
    rows=tr.read(rec.OUT/'events.json')
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    if set(bank)&{r['source'] for r in read_csv(OUT/'sources.csv')}:
        raise ValueError('Source ID overlap')
    write_json(OUT/'protocol.json',dict(script=sha256(__file__),model=sha256(OUT/'axes.json'),
        primary='matched',first=True,proxy=True,threshold='maximum train/dev normal confirmed score',
        controls=68,comparison='centroid and hand prompts',test_used=False))
    features,sections=cc.inputs(bank)
    predictions={k:scores(v,axes) for k,v in features.items()}
    levels=[]
    ranks={n:[] for n in names}
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        if set(train)&set(dev+held) or set(dev)&set(held) or set(sections)-set(train):
            raise ValueError('Training overlap')
        normal=[predictions[k] for k in train+dev if labels[k] is None]
        for k,parts in sections.items():
            if labels[k] is not None:
                raise ValueError('Calibration label mismatch')
            normal.extend(scores(seq,axes) for seq in parts)
        limits=torch.cat(normal).amax(0)
        if not torch.isfinite(limits).all():
            raise ValueError('Invalid threshold')
        levels.append(dict(zip(names,limits.tolist())))
        for r in rows:
            if r['fold']!=i:
                continue
            k,c=r['key'],r['contact']
            times=bank[k][1]
            if k in train+dev or (c is not None and (k not in held or labels[k]!=c or max(times)>=c)):
                raise ValueError('Evaluation mismatch')
            for j,n in enumerate(names):
                v=predictions[k][:,j]
                r[n]=tr.alarms(v.tolist(),times,float(limits[j]))
                if c is not None:
                    lead=c-torch.tensor(times,dtype=torch.double)
                    p=v[(lead>=1)&(lead<=3)&torch.isfinite(v)]
                    q=v[(lead>3)&torch.isfinite(v)]
                    if len(p) and len(q):
                        gap=p[:,None]-q[None,:]
                        ranks[n].append(float(((gap>0).double()+.5*(gap==0)).mean()))
            r['combined']=rec.merge(r['motion_only_guard'],r['matched'])
    report=rec.evaluate(rows,['motion_only_guard',*names,'combined'])
    ranking={k:dict(n=len(v),average=mean(v)) for k,v in ranks.items()}
    write_json(OUT/'events.json',rows)
    write_json(OUT/'results.json',dict(alarms=report,thresholds=levels,ranks=ranking))
    print(report,ranking)


if __name__=='__main__':
    run()
