"""Evaluate both UT heads with the same Re-DID development calibration."""
import numpy as np
from src import articulation_trial as trial
from src.foundation_io import sha256,write_json

OUT,read,rec,common,dm=trial.OUT,trial.read,trial.rec,trial.common,trial.dm


def transfer():
    spec=read(OUT/'plan.json')
    if spec['code']!=sha256(trial.__file__) or spec['features']!=sha256(trial.pa.__file__):
        raise ValueError('Changed UT implementation')
    head=read(OUT/'all.json')
    prior=common.dr.model()
    base=dict(prior,reference=head['reference'])
    plan,_,_,labels=rec.m.prior.fit.prepare()
    controls={r['key']:r for r in read(common.pc.OUT/'plan.json')['rows']}
    sources=rec.m.fc.sources()
    trained=set(read(trial.dt.inp.iv.ROOT/'ut/plan.json')['source'].values())
    if trained & {r['digest'] for r in sources.values()} or len(controls)!=68:
        raise ValueError('Training overlap')
    rows=read(rec.OUT/'events.json')
    folds=[rec.m.prior.fit.d.dt.partitions(plan,i) for i in range(5)]
    keys=set().union(*(dev for _,dev,_ in folds),{r['key'] for r in rows})
    banks={mode:{} for mode in trial.modes}
    for k in sorted(keys):
        r=sources[k]
        context=controls.get(k,dict(key=k,digest=r['digest'],cohort='main'))
        if context['digest']!=r['digest'] or (k in labels and labels[k] is not None and max(r['times'])>=labels[k]):
            raise ValueError('Invalid frames')
        scenes,obs=common.load_pose(context,r['times'])
        tracker=dm.df.Tracker()
        frames=[tracker.step(t,s,obs[j]) for j,(t,s) in enumerate(zip(r['times'],scenes,strict=True))]
        trial.augment(frames)
        for mode,model in zip(trial.modes,(base,head)):
            banks[mode][k]=trial.evaluate(frames,model)
    levels=[]
    for i,(train,dev,held) in enumerate(folds):
        if set(dev)&set(held) or set(controls)&set(train+dev):
            raise ValueError('Fold contamination')
        for mode,bank in banks.items():
            stats=dm.calibrate(bank,'two_stage',dev,labels)
            levels.append(dict(mode=mode,fold=i,**stats))
            for r in rows:
                if r['fold']!=i:
                    continue
                k=r['key']
                if r['contact'] is not None and (k not in held or labels[k]!=r['contact']):
                    raise ValueError('Held event drift')
                r[mode]=dm.emit(bank[k],'two_stage',stats['level'])
                r[mode+'_union']=rec.merge(r['motion_only_guard'],r[mode])
    result=rec.evaluate(rows,['motion_only_guard',*trial.modes,*[n+'_union' for n in trial.modes]])
    write_json(OUT/'transfer_events.json',rows)
    write_json(OUT/'transfer.json',dict(model=sha256(OUT/'all.json'),script=sha256(__file__),levels=levels,events=result))
    print(result)


if __name__=='__main__':
    transfer()
