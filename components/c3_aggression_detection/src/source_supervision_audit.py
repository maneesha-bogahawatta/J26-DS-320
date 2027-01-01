"""Paired, recording-level uncertainty for the exploratory label study."""
from pathlib import Path
import numpy as np
import torch
from src.source_supervision_trial import raw,rf,curate,ARMS


def ranks(dev,forest):
    scores=rf.predict(forest,dev)
    result={}
    for c,pred in zip(dev[0],scores,strict=True):
        k=c['video_id']
        onset=dev[1][k]['contact_s']
        if onset is None:
            continue
        dt=onset-np.array([r['t_s'] for r in c['records']])
        a=np.array(pred)[(dt>=1.1)&(dt<=2.9)]
        b=np.array(pred)[dt>=3.2]
        if len(a) and len(b):
            d=a[:,None]-b[None,:]
            result[k]=float(np.mean((d>0)+.5*(d==0)))
    return result


def audit(folder):
    selection=raw.read(folder/'selection.json')
    rows=raw.read(raw.ROOT/'plan.json')['rows']
    groups={r['key']:r['group'] for r in rows}
    train,dev=[raw.load(rows,k) for k in ('fit','dev')]
    seen={}
    scores={}
    report={}
    for arm in ARMS:
        source,labels=curate(train,groups,arm)
        if arm!='original':
            path=folder/(arm+'_provisional.json')
            assert labels==raw.read(path)['targets']
            digest=raw.sha256(path)
            if digest in seen:
                report[arm]=dict(identical_targets_to=seen[digest])
                continue
            seen[digest]=arm
        scores[arm]=ranks(dev,rf.fit(source))
        keys=sorted(scores['original'])
        assert sorted(scores[arm])==keys
        means=np.array([scores[arm][k] for k in keys])
        assert np.isclose(means.mean(),selection['arms'][arm]['development_rank']['mean'])
        if arm=='original':
            baseline=means
            continue
        delta=means-baseline
        unique=sorted({groups[k] for k in keys})
        d=np.array([np.mean([v for v,k in zip(delta,keys) if groups[k]==g]) for g in unique])
        draws=np.random.default_rng(42).choice(d,size=(10000,len(d)),replace=True).mean(1)
        report[arm]=dict(groups=len(d),mean_change=float(d.mean()),
                         paired_interval=np.quantile(draws,[.025,.975]).tolist(),
                         improved=int((d>0).sum()),worse=int((d<0).sum()))
    print(report)
    raw.write_json(folder/'paired_uncertainty.json',report)


if __name__=='__main__':
    torch.set_num_threads(3)
    audit(raw.ROOT/'supervision')
