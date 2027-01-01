"""UT scene-held comparison and transfer to frozen Re-DID folds."""
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from src import solo_supervision as sup, common_controls as common, motion_recurrence as rec
from src.foundation_io import sha256,write_json,write_csv

solo=sup.solo
dm=solo.dm
read=rec.read
OUT=Path('outputs/solo_role_20261226')
MODES=('both','main')


def fit(data,keys,mode):
    if mode not in MODES:
        raise ValueError('Unknown treatment')
    values=[]
    subset={}
    for k in sorted(keys):
        rows=[]
        for row in data[k]['rows']:
            kind=row['kind']
            if mode=='main' and kind=='partner':
                continue
            rows.append(dict(kind='physical' if kind in ('partner','main') else kind,x=row['x']))
            values.append(row['x'])
        subset[k]=dict(rows=rows)
    values=np.stack(values)
    mu=np.nansum(values,axis=0)/np.maximum(np.isfinite(values).sum(0),1)
    for v in subset.values():
        for row in v['rows']:
            row['x']=solo.pa.fill(row['x'],mu)
    head=dm.train_head(subset,sorted(keys),['physical'],['social','quiet'],len(mu))
    return dict(head=head,mean=mu.tolist(),train=sorted(keys),mode=mode)


def compare(v,model):
    # Compare the main actor with the other participant at the very same instant.
    pairs={}
    for row in v['rows']:
        if row['kind'] in ('main','partner'):
            pairs.setdefault(row['j'],{})[row['kind']]=dm.score(model['head'],solo.pa.fill(row['x'],model['mean']))
    delta=[p['main']-p['partner'] for p in pairs.values() if len(p)==2]
    return [float(x>0)+.5*(x==0) for x in delta]


def train():
    data,stats=sup.data()
    rows=[]
    for scene in [0,1,None]:
        keys=sorted(k for k,v in data.items() if v['scene']!=scene)
        for mode in MODES:
            model=fit(data,keys,mode)
            write_json(OUT/f'{mode}_{scene}.json',model)
            if scene is None:
                continue
            traces={k:solo.score_stream(v['obs'],model) for k,v in data.items()}
            level=max(s['solo'][0] for k in keys for t,s in traces[k] if t<data[k]['first']-3)
            for k,v in data.items():
                if k in keys:
                    continue
                c=v['first']
                trace=[(t,s) for t,s in traces[k] if t<c]
                alerts=dm.emit(trace,'solo',level)
                role=compare(v,model)
                rows.append(dict(key=k,mode=mode,scene=scene,level=level,
                     role_pairs=len(role),role_win=float(np.mean(role)) if role else None,
                     usable=sum(1<=c-t<=3 and s['solo'][1] is not None for t,s in trace),
                     status=rec.m.prior.cohort.classify(c,next(iter(alerts),None))))
    write_csv(OUT/'ut.csv',rows)
    for mode in MODES:
        sub=[r for r in rows if r['mode']==mode]
        values=[r['role_win'] for r in sub if r['role_pairs']]
        stats[mode]=dict(status=dict(Counter(r['status'] for r in sub)),eligible=sum(r['usable']>0 for r in sub),
            roles=len(values),comparisons=sum(r['role_pairs'] for r in sub),win=float(np.mean(values)) if values else None)
    write_json(OUT/'ut.json',stats)
    print(stats,flush=True)


def transfer():
    models={mode:read(OUT/f'{mode}_None.json') for mode in MODES}
    plan,_,_,labels=rec.m.prior.fit.prepare()
    controls={r['key']:r for r in read(common.pc.OUT/'plan.json')['rows']}
    sources=rec.m.fc.sources()
    trained=set(read(sup.iv.ROOT/'ut/plan.json')['source'].values())
    if trained & {r['digest'] for r in sources.values()} or len(controls)!=68:
        raise ValueError('Training overlap')
    rows=read(rec.OUT/'events.json')
    folds=[rec.m.prior.fit.d.dt.partitions(plan,i) for i in range(5)]
    keys=set().union(*(dev for _,dev,_ in folds),{r['key'] for r in rows})
    banks={mode:{} for mode in MODES}
    for k in sorted(keys):
        r=sources[k]
        context=controls.get(k,dict(key=k,digest=r['digest'],cohort='main'))
        if context['digest']!=r['digest'] or (k in labels and labels[k] is not None and max(r['times'])>=labels[k]):
            raise ValueError('Invalid frames')
        scenes,obs=common.load_pose(context,r['times'])
        tracker=dm.df.Tracker()
        frames=[tracker.step(t,s,obs[j]) for j,(t,s) in enumerate(zip(r['times'],scenes,strict=True))]
        observations=list(solo.observe(frames))
        for mode,model in models.items():
            banks[mode][k]=solo.score_stream(observations,model)
    levels=[]
    for i,(train_ids,dev,held) in enumerate(folds):
        if set(dev)&set(held) or set(controls)&set(train_ids+dev):
            raise ValueError('Fold contamination')
        for mode,bank in banks.items():
            stats=dm.calibrate(bank,'solo',dev,labels)
            levels.append(dict(mode=mode,fold=i,**stats))
            for r in rows:
                if r['fold']!=i:
                    continue
                k=r['key']
                c=r['contact']
                if c is not None:
                    if k not in held or labels[k]!=c:
                        raise ValueError('Held event drift')
                    r['eligible']=sum(1<=c-t<=3 and s['solo'][1] is not None for t,s in bank[k])
                r[mode]=dm.emit(bank[k],'solo',stats['level'])
                r[mode+'_union']=rec.merge(r['motion_only_guard'],r[mode])
    result=rec.evaluate(rows,['motion_only_guard',*MODES,*[n+'_union' for n in MODES]])
    eligible=sum(r.get('eligible',0)>0 for r in rows)
    write_json(OUT/'events.json',rows)
    write_json(OUT/'transfer.json',dict(levels=levels,events=result,eligible=eligible))
    print(eligible,result)


if __name__=='__main__':
    torch.set_num_threads(1)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),model=sha256(solo.__file__),
        supervision=sha256(sup.__file__),workbook=sha256(sup.iv.DATA/'labels.xls'),
        primary='main',comparison='both',threshold='existing dyad calibration',posthoc=True))
    train()
    transfer()
