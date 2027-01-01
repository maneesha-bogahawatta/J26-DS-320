"""Constrain a person-only classifier with simultaneous partner comparisons."""
from collections import Counter
import torch
import numpy as np
from src import solo_trial as trial
from src.foundation_io import sha256,write_json,write_csv

OUT=trial.OUT/'matched'
read=trial.read
solo=trial.solo
dm=trial.dm


def contrasts(rows,scale):
    paired={}
    for r in rows:
        if r['kind'] in ('main','partner'):
            paired.setdefault((r['uid'],r['j']),{})[r['kind']]=r['x']
    by_action={}
    for (uid,j),pair in paired.items():
        if len(pair)==2:
            # Only observed coordinates on both sides may influence the difference.
            gap=(pair['main']-pair['partner'])/scale
            by_action.setdefault(uid,[]).append(np.clip(np.nan_to_num(gap),-4,4))
    return [np.mean(x,axis=0) for x in by_action.values()]


def fit(data,keys,base):
    if set(keys)!=set(base['train']):
        raise ValueError('Split mismatch')
    h=base['head']
    scale=np.array(h['scale'])
    deltas=[contrasts(data[k]['rows'],scale) for k in keys]
    d=torch.as_tensor(np.stack([np.mean(x,axis=0) for x in deltas if x]),dtype=torch.double)
    if len(d)<2:
        raise ValueError('Insufficient paired recordings')
    ref=torch.tensor(h['beta'][:-1],dtype=torch.double)
    w=ref.clone().requires_grad_()
    opt=torch.optim.LBFGS([w],max_iter=50,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.softplus(-d@w).mean()+.5*(w-ref).square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(base,mode='matched',paired_sources=len(d),head=dict(h,beta=w.detach().tolist()+[h['beta'][-1]]))


def ut():
    data,_=trial.sup.data()
    rows=[]
    for scene in (0,1,None):
        keys=sorted(k for k,v in data.items() if v['scene']!=scene)
        model=fit(data,keys,read(trial.OUT/f'main_{scene}.json'))
        write_json(OUT/f'model_{scene}.json',model)
        if scene is None:
            break
        traces={k:solo.score_stream(v['obs'],model) for k,v in data.items()}
        level=max(s['solo'][0] for k in keys for t,s in traces[k] if t<data[k]['first']-3)
        for k,v in data.items():
            if k in keys:
                continue
            c=v['first']
            alerts=dm.emit([(t,s) for t,s in traces[k] if t<c],'solo',level)
            scores=trial.compare(v,model)
            rows.append(dict(key=k,role=float(np.mean(scores)) if scores else None,
                 status=trial.rec.m.prior.cohort.classify(c,next(iter(alerts),None))))
    write_csv(OUT/'ut.csv',rows)
    result=dict(win=float(np.mean([r['role'] for r in rows if r['role'] is not None])),
                status=dict(Counter(r['status'] for r in rows)))
    write_json(OUT/'ut.json',result)
    print(result,flush=True)


def transfer():
    rows=read(trial.OUT/'events.json')
    plan,_,_,labels=trial.rec.m.prior.fit.prepare()
    controls={r['key']:r for r in read(trial.common.pc.OUT/'plan.json')['rows']}
    sources=trial.rec.m.fc.sources()
    trained=set(read(trial.sup.iv.ROOT/'ut/plan.json')['source'].values())
    if trained & {r['digest'] for r in sources.values()} or len(controls)!=68:
        raise ValueError('Training overlap')
    folds=[trial.rec.m.prior.fit.d.dt.partitions(plan,i) for i in range(5)]
    keys=set().union(*(dev for _,dev,_ in folds),{r['key'] for r in rows})
    models={'main':read(trial.OUT/'main_None.json'),'matched':read(OUT/'model_None.json')}
    banks={name:{} for name in models}
    for k in sorted(keys):
        r=sources[k]
        context=controls.get(k,dict(key=k,digest=r['digest'],cohort='main'))
        if context['digest']!=r['digest'] or (k in labels and labels[k] is not None and max(r['times'])>=labels[k]):
            raise ValueError('Invalid frames')
        scenes,obs=trial.common.load_pose(context,r['times'])
        tracker=dm.df.Tracker()
        frames=[tracker.step(t,s,obs[j]) for j,(t,s) in enumerate(zip(r['times'],scenes,strict=True))]
        observations=list(solo.observe(frames))
        for name,model in models.items():
            banks[name][k]=solo.score_stream(observations,model)
    levels=[]
    for i,(train_ids,dev,held) in enumerate(folds):
        if set(dev)&set(held) or set(controls)&set(train_ids+dev):
            raise ValueError('Overlap')
        for mode,bank in banks.items():
            stats=dm.calibrate(bank,'solo',dev,labels)
            levels.append(dict(mode=mode,fold=i,**stats))
            for r in rows:
                if r['fold']!=i:
                    continue
                k=r['key']
                if r['contact'] is not None and (k not in held or labels[k]!=r['contact']):
                    raise ValueError('Wrong event')
                alerts=dm.emit(bank[k],'solo',stats['level'])
                if mode=='main' and alerts!=r[mode]:
                    raise ValueError('Baseline replay drift')
                r[mode]=alerts
                r[mode+'_union']=trial.rec.merge(r['motion_only_guard'],alerts)
    result=trial.rec.evaluate(rows,['matched','matched_union'])
    write_json(OUT/'events.json',rows)
    write_json(OUT/'transfer.json',dict(levels=levels,events=result))
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    spec=read(trial.OUT/'plan.json')
    if spec['code']!=sha256(trial.__file__) or spec['model']!=sha256(solo.__file__) or spec['supervision']!=sha256(trial.sup.__file__):
        raise ValueError('Code changed')
    write_json(OUT/'plan.json',dict(script=sha256(__file__),base=sha256(trial.OUT/'events.json'),posthoc=True))
    ut()
    transfer()
