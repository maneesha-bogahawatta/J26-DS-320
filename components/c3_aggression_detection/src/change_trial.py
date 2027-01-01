"""Frozen cross-fold trial for semantic innovation."""
from pathlib import Path
from statistics import mean
import io
import numpy as np
import torch
from src import change_residual as cr, transition_rescue as tr, motion_recurrence as rec
from src.foundation_io import sha256,write_json,write_new

OUT=Path('outputs/change_smooth_20261226')
MODES=('change','innovation')


def inputs(bank):
    cache={}
    hashes=tr.read(tr.pc.fc.ROOT/'hashes.json')
    for k,(x,times) in bank.items():
        path=tr.pc.fc.ROOT/(k+'.npz')
        if sha256(path)!=hashes[k]:
            raise ValueError('Scene drift')
        with np.load(path) as z:
            cache[k]=cr.series(x,z['segment'].tolist(),times)
    extras={}
    for k,h in tr.read(tr.n.ns.OUT/'receipt.json').items():
        path=tr.n.ns.OUT/(k+'.npz')
        if sha256(path)!=h:
            raise ValueError('Normal drift')
        with np.load(path) as z:
            extras[k]=[cr.series(torch.from_numpy(v),[0]*len(v),np.arange(len(v))*.4) for v in z.values()]
    return cache,extras


def fit(train,dev,labels,cache,extras,bank,mode):
    groups={k:[cache[k]]+extras.get(k,[]) for k in train+dev if labels[k] is None}
    forecast=cr.forecast([groups[k] for k in train if k in groups]) if mode=='innovation' else None
    pairs=[]
    normals=[]
    for k in train:
        if k in groups:
            normal=torch.cat([z[age>=4] for z,age in [cr.encode(v,forecast) for v in groups[k]]])
            if len(normal):
                normals.append(normal)
        else:
            z,age=cr.encode(cache[k],forecast)
            lead=labels[k]-torch.tensor(bank[k][1],dtype=torch.double)
            p=z[(age>=4)&(lead>=1.2)&(lead<=3.2)]
            q=z[(age>=4)&(lead>4.2)]
            if len(p) and len(q):
                pairs.append((p,q))
    w=cr.learn(pairs,normals)
    level=max(float(cr.score(cr.encode(v,forecast),w).max()) for vs in groups.values() for v in vs)
    if not np.isfinite(level):
        raise ValueError('No calibration data')
    return dict(forecast=forecast,w=w,level=level,pairs=len(pairs),train=train,dev=dev)


def run():
    torch.set_num_threads(1)
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache,extras=inputs(bank)
    rows=tr.read(rec.OUT/'events.json')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),model=sha256(cr.__file__),modes=MODES,
          upstream=sha256(rec.OUT/'events.json'),primary='innovation + existing guard',
          calibration='maximum confirmed score on training and development normals',exploratory=True))
    fits=[]
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        if set(train)&set(dev+held) or set(dev)&set(held) or set(extras)-set(train) or any(labels[k] is not None for k in extras):
            raise ValueError('Training leakage')
        for mode in MODES:
            state=fit(train,dev,labels,cache,extras,bank,mode)
            path=OUT/f'{mode}_{i}.pt'
            if not path.exists():
                buf=io.BytesIO()
                torch.save(state,buf)
                write_new(path,buf.getvalue())
            saved=torch.load(path,map_location='cpu',weights_only=True)
            for k,v in state.items():
                if not (torch.equal(v,saved[k]) if torch.is_tensor(v) else v==saved[k]):
                    raise ValueError('Refit drift')
            fits.append(dict(mode=mode,fold=i,pairs=state['pairs'],level=state['level'],hash=sha256(path)))
            for r in rows:
                if r['fold']!=i:
                    continue
                k,c=r['key'],r['contact']
                times=bank[k][1]
                if k in train+dev or (c is not None and (k not in held or max(times)>=c or abs(c-labels[k])>1e-6)):
                    raise ValueError('Held source')
                seq=cr.encode(cache[k],state['forecast'])
                z=cr.score(seq,state['w'])
                r[mode]=tr.alarms(z.tolist(),times,state['level'])
                r[mode+'_union']=rec.merge(r['motion_only_guard'],r[mode])
                if c is not None:
                    lead=c-torch.tensor(times,dtype=torch.double)
                    p=z[torch.isfinite(z)&(lead>=1)&(lead<=3)]
                    q=z[torch.isfinite(z)&(lead>3)]
                    r[mode+'_eligible']=len(p)
                    if len(p) and len(q):
                        delta=p[:,None]-q[None,:]
                        r[mode+'_rank']=float(((delta>0).double()+.5*(delta==0)).mean())
            print(i,mode,state['pairs'],state['level'],flush=True)
    report=rec.evaluate(rows,['motion_only_guard',*MODES,*[s+'_union' for s in MODES]])
    ranks={}
    for mode in MODES:
        vals=[r[mode+'_rank'] for r in rows if mode+'_rank' in r]
        ranks[mode]=dict(n=len(vals),mean=mean(vals),eligible=sum(r.get(mode+'_eligible',0)>0 for r in rows))
    write_json(OUT/'events.json',rows)
    write_json(OUT/'results.json',dict(fits=fits,events=report,ranks=ranks))
    print(report,ranks)


if __name__=='__main__':
    run()
