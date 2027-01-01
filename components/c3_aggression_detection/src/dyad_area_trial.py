"""Fit on UT-Interaction and test frozen dyad path encoders across datasets."""
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from src import articulation_trial as at, dyad_area as da
from src.foundation_io import sha256,write_json

OUT=Path('outputs/dyad_area_v1')
read,dm,rec,common=at.read,at.dm,at.rec,at.common
tr=rec.m.prior


def fit(data,keys,mode):
    samples={k:dict(rows=[dict(kind=r['kind'],x=v[mode]) for r in data[k]['rows']
                          if (v:=data[k]['paths'][r['j']].get(r['pair'])) is not None]) for k in keys}
    counts=Counter(r['kind'] for v in samples.values() for r in v['rows'])
    width=len(next(r['x'] for v in samples.values() for r in v['rows']))
    head=dm.train_head(samples,keys,['physical'],['social','other','quiet'],width)
    return dict(train=keys,head=head,counts=dict(counts),mode=mode)


def trace(frames,paths,model):
    last={}
    results=[]
    for frame,entry in zip(frames,paths,strict=True):
        current={p:dm.score(model['head'],item[model['mode']]) for p,item in entry.items()}
        best=max(((min(z,last[p]),p) for p,z in current.items() if p in last),default=(0.,None))
        results.append((frame['t'],dict(path=best)))
        last=current
    return results


def train():
    data=at.dt.sup.prepare()
    for d in data.values():
        d['paths']=da.extract(d['frames'])
    stats=[]
    models={}
    for scene in (0,1,None):
        keys=sorted(k for k,v in data.items() if v['scene']!=scene)
        for mode in da.MODES:
            model=fit(data,keys,mode)
            write_json(OUT/f'{mode}_{scene}.json',model)
            if scene is None:
                models[mode]=model
                continue
            for k,d in data.items():
                if k in keys:
                    continue
                def values(kind):
                    return [dm.score(model['head'],v[mode]) for r in d['rows'] if r['kind']==kind
                            and (v:=d['paths'][r['j']].get(r['pair'])) is not None]
                p,q=values('physical'),values('social')
                rank=None
                if p and q:
                    diff=np.subtract.outer(p,q)
                    rank=float(np.mean((diff>0)+.5*(diff==0)))
                stats.append(dict(key=k,scene=scene,mode=mode,n=len(p),social=len(q),rank=rank))
    write_json(OUT/'held_scene.json',stats)
    print('UT',[(mode,models[mode]['counts']) for mode in da.MODES],flush=True)
    return models


def run():
    torch.set_num_threads(1)
    prior=tr.cohort.u.ROOT/'results.json'
    write_json(OUT/'plan.json',dict(code=sha256(__file__),paths=sha256(da.__file__),
               ut=sha256(at.dt.inp.UT/'hashes.json'),player=sha256(rec.OUT/'events.json'),v1=sha256(prior),
               endpoint='first alarm 1-3s',primary='ordered',calibration='max dev normal score',
               confirmation='minimum over adjacent same-pair scores',exploratory=True))
    models=train()
    plan,_,_,labels=tr.fit.prepare()
    controls={r['key']:r for r in read(common.pc.OUT/'plan.json')['rows']}
    sources=rec.m.fc.sources()
    trained=set(read(at.dt.inp.iv.ROOT/'ut/plan.json')['source'].values())
    if trained & {r['digest'] for r in sources.values()} or len(controls)!=68:
        raise ValueError('Training overlap')
    rows=read(rec.OUT/'events.json')
    reference={r['key']:r for r in read(prior)}
    folds=[tr.fit.d.dt.partitions(plan,i) for i in range(5)]
    keys=set().union(*(set(k for k in dev if labels[k] is None) for _,dev,_ in folds),{r['key'] for r in rows})
    banks={mode:{} for mode in da.MODES}
    for k in sorted(keys):
        r=sources[k]
        context=controls.get(k,dict(key=k,digest=r['digest'],cohort='main'))
        if context['digest']!=r['digest'] or (k in labels and labels[k] is not None and max(r['times'])>=labels[k]):
            raise ValueError('Invalid frames')
        scenes,obs=common.load_pose(context,r['times'])
        tracker=dm.df.Tracker()
        frames=[tracker.step(t,s,obs[j]) for j,(t,s) in enumerate(zip(r['times'],scenes,strict=True))]
        paths=da.extract(frames)
        for mode,model in models.items():
            banks[mode][k]=trace(frames,paths,model)
    levels=[]
    for i,(train_ids,dev,held) in enumerate(folds):
        if set(dev)&set(held) or set(controls)&set(train_ids+dev):
            raise ValueError('Fold contamination')
        for mode,bank in banks.items():
            level=max(z['path'][0] for k in dev if labels[k] is None for t,z in bank[k])
            if not 0<level<1:
                raise ValueError('Invalid calibration')
            levels.append(dict(mode=mode,fold=i,level=level))
            for r in rows:
                if r['fold']!=i:
                    continue
                k,c=r['key'],r['contact']
                if (c is not None and (k not in held or labels[k]!=c)) or reference[k]['contact']!=c:
                    raise ValueError('Held drift')
                r['V1']=reference[k]['V1']
                r[mode]=dm.emit(bank[k],'path',level)
                r[mode+'_union']=rec.merge(r['motion_only_guard'],r[mode])
                if c is not None:
                    r['available']=any(1<=c-t<=3 and z['path'][1] is not None for t,z in bank[k])
    results=rec.evaluate(rows,['V1','motion_only_guard',*da.MODES,*[n+'_union' for n in da.MODES]])
    write_json(OUT/'events.json',rows)
    report=dict(results=results,levels=levels,available=sum(r.get('available',False) for r in rows))
    write_json(OUT/'report.json',report)
    print(report)


if __name__=='__main__':
    run()
