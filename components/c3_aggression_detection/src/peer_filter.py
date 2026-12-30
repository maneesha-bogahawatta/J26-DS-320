"""A veto after the existing cooldown. No new proposals or backdating."""
import torch
from src import peer_trial as pt
from src.foundation_io import sha256,write_json,write_csv

OUT=pt.OUT/'filter'
read,pw,tr=pt.read,pt.pw,pt.tr


def lower_tail(parts):
    # Equal mass for each available development fight, uniform over valid target ticks.
    if len(parts)<2 or any(not len(x) or not torch.isfinite(x).all() for x in parts):
        raise ValueError('Insufficient validation support')
    x,ix=torch.cat(parts).sort()
    weights=torch.cat([torch.full_like(r,1./len(r)) for r in parts])[ix]
    return float(x[torch.where(weights.cumsum(0)>=.1*len(parts))[0][0]])


def run():
    torch.set_num_threads(1)
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache=pt.u.features(bank)
    rows=read(pt.OUT/'events.json')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),events=sha256(pt.OUT/'events.json'),
               folds=[sha256(pt.OUT/f'fold{i}.json') for i in range(5)],primary='peer_peak',
               target='weighted 10th percentile of usable development fight target scores',
               missing='abstain',exploratory=True))
    levels=[]
    points=[]
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        state=read(pt.OUT/f'fold{i}.json')
        if train!=state['train'] or dev!=state['dev'] or set(state['prototypes'])-set(train):
            raise ValueError('Training mismatch')
        proto={k:torch.tensor(p,dtype=torch.double) for k,p in state['prototypes'].items()}
        for n in pt.MODES:
            w=torch.tensor(state['weights'][n],dtype=torch.double)
            def score(k):
                return pw.scores(*pw.features(cache[k],proto),w)
            valid=[]
            for k in dev:
                if labels[k] is not None:
                    _,target=pw.masks(bank[k][1],labels[k])
                    s=score(k)
                    values=s[target & torch.isfinite(s)]
                    if len(values):
                        valid.append(values)
            level=lower_tail(valid)
            levels.append(dict(fold=i,model=n,n=len(valid),level=level))
            for r in rows:
                if r['fold']!=i:
                    continue
                k=r['key']
                if k in train+dev or (r['contact'] is not None and k not in held):
                    raise ValueError('Held mismatch')
                result=[]
                r[n+'_filtered']=result
                if not r['motion_only_guard']:
                    continue
                t=bank[k][1]
                s=score(k)
                if tr.alarms(s.tolist(),t,state['levels'][n])!=r[n]:
                    raise ValueError('Replay drift')
                for alarm in r['motion_only_guard']:
                    j=t.index(alarm)
                    ok=bool(torch.isfinite(s[j]) and s[j]>=level)
                    if ok:
                        result.append(alarm)
                    points.append(dict(fold=i,model=n,key=k,t=alarm,ok=ok,level=level,
                        score=float(s[j]) if torch.isfinite(s[j]) else None))
    result=pt.rec.evaluate(rows,['motion_only_guard',*[n+'_filtered' for n in pt.MODES]])
    write_csv(OUT/'points.csv',points)
    write_json(OUT/'report.json',dict(results=result,levels=levels))
    print(result)


if __name__=='__main__':
    run()
