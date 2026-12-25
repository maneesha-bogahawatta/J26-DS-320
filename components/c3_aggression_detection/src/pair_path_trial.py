"""UT scene transfer and five-fold Re-DID/controls replay on the frame clock."""
from pathlib import Path
import numpy as np
from src import pair_path as pp,dyad_replay as dr,crowd_confirmation as cc
from src.foundation_io import sha256,write_json,write_csv

OUT=Path('outputs/pair_path_20261225')


def train():
    data=dr.study.sup.prepare()
    results=[]
    for s in (0,1):
        a,b=([k for k,v in data.items() if (v['scene']==s)==flag] for flag in (False,True))
        w=pp.fit_path(*pp.examples(data,a))
        x,y=pp.examples(data,b)
        for name,f in [('hold',pp.hold(x)),('forecast',pp.predict(x,w))]:
            loss=((y-f)**2).reshape(len(y),3,-1)
            results.append(dict(scene=s,n=len(x),model=name,mse=float(loss.mean()),by_horizon=loss.mean((0,2)).tolist()))
    print(results,flush=True)
    x,y=pp.examples(data,list(data))
    w=pp.fit_path(x,y)
    d=pp.fit(data,list(data),w)
    write_json(OUT/'head.json',dict(code=sha256(pp.__file__),trial=sha256(__file__),ut=sha256(dr.inp.UT/'hashes.json'),
                                    loss=results,n=len(x),weights=w.tolist(),direction=d.tolist()))
    return w,d


def run():
    w,d=train()
    plan,rows,more=dr.plan_sources()
    roster=cc.read(cc.ROOT/'results.json')
    fresh={r['key'] for r in roster if r['cohort']=='fresh'}
    folds={r['source']:r['fold'] for r in dr.read(dr.prior.ROOT/'results.json')['records']['combined_guard']}
    devs=[dr.OLD.base.dt.partitions(plan,i)[1] for i in range(5)]
    devs=[[k for k in keys if rows[k]['label']['contact_s'] is None] for keys in devs]
    bank={}
    seen=set()
    def trace(k):
        if k in bank:
            return bank[k]
        folder=cc.ROOT/'restarts/pose' if k in fresh else dr.OLD.extra.ROOT if k in more else dr.inp.det.OUT
        p=folder/(k+'.npz')
        if sha256(p)!=cc.read(folder/'hashes.json')[k]:
            raise ValueError('Cache drift')
        with np.load(p) as z:
            digest=str(z['digest'])
            if digest in seen or str(z['weights'])!=dr.inp.det.SHA:
                raise ValueError('Repeated file or detector drift '+k)
            seen.add(digest)
            bank[k]=list(pp.stream(pp.df.sequence(z),w,d))
        return bank[k]
    thresholds=[max(s for k in keys for _,(s,_) in trace(k) if s is not None) for keys in devs]
    write_json(OUT/'levels.json',dict(levels=thresholds,development=devs))
    output=[]
    for r in roster:
        if r['cohort'] not in ('main','extra','fresh','fight'):
            continue
        k=r['key']
        fold=0 if k in fresh else folds[k]
        if k in devs[fold]:
            raise ValueError('Calibration overlap')
        tr=trace(k)
        c=r['contact']
        if c is not None:
            tr=[row for row in tr if row[0]<c]
        alerts=pp.emit(tr,thresholds[fold])
        lead=c-alerts[0] if alerts and c is not None else None
        output.append(dict(key=k,fold=fold,seconds=r['seconds'],contact=c,cohort=r['cohort'],alerts=len(alerts),
            first=alerts[0] if alerts else None,lead=lead,timely=lead is not None and 1<=lead<=3,
            usable=sum(s is not None for _,(s,_) in tr),
            opportunity=any(s is not None and c is not None and 1<=c-t<=3 for t,(s,_) in tr)))
    pos=[r for r in output if r['contact'] is not None]
    neg=[r for r in output if r['contact'] is None]
    assert (len(pos),len(neg))==(26,68)
    seconds=sum(r['seconds'] for r in neg)
    n=sum(r['alerts'] for r in neg)
    stats=dict(timely=sum(r['timely'] for r in pos),opportunity=sum(r['opportunity'] for r in pos),
               silent=sum(r['first'] is None for r in pos),seconds=seconds,alarms=n,rate=n*3600/seconds)
    write_csv(OUT/'events.csv',output)
    write_json(OUT/'summary.json',stats)
    print(stats)


if __name__=='__main__':
    run()
