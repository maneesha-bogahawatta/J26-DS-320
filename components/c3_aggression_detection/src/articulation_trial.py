"""Cross-setting UT training and pre-contact transfer of opponent-relative pose."""
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from src import pair_articulation as pa, dyad_trial as dt, common_controls as common
from src import motion_recurrence as rec
from src.foundation_io import sha256,write_json,write_csv

dm=dt.dm
read=dt.read
OUT=Path('outputs/articulation_20261226')
modes=('geometry','articulation')


def augment(frames):
    for frame,extra in zip(frames,pa.observations(frames),strict=True):
        for pair,(x,n) in list(frame['pairs'].items()):
            y=extra.get(pair,np.full(len(pa.NAMES)*4,np.nan))
            frame['pairs'][pair]=(np.r_[x,y],n)


def train(data,keys,base):
    if set(keys)!=set(base['train']):
        raise ValueError('Training mismatch')
    values=np.array([r['x'] for k in keys for r in data[k]['rows'] if r['kind'] in ('physical','social')])
    count=np.isfinite(values).sum(0)
    mu=np.nansum(values,axis=0)/np.maximum(count,1)
    fit={k:dict(rows=[dict(r,x=pa.fill(r['x'],mu)) for r in data[k]['rows']]) for k in keys}
    head=dm.train_head(fit,sorted(keys),['physical'],['social'],len(mu))
    return dict(base,physical=head,reference=mu.tolist(),observed=count.tolist())


def evaluate(frames,head):
    def stream():
        for f in frames:
            yield dict(f,pairs={p:(pa.fill(x,head['reference']),n) for p,(x,n) in f['pairs'].items()})
    return dm.trace(stream(),head)


def ut():
    for n,h in read(dt.OUT/'frozen.json').items():
        if sha256(dt.OUT/n)!=h:
            raise ValueError('Dyad drift')
    data=dt.sup.prepare()
    for v in data.values():
        augment(v['frames'])
        for r in v['rows']:
            r['x']=v['frames'][r['j']]['pairs'][r['pair']][0]
    records=[]
    for scene in (0,1,None):
        keys=sorted(k for k,v in data.items() if v['scene']!=scene)
        name='all' if scene is None else f'scene{scene}'
        base=read(dt.OUT/(name+'.json'))
        new=train(data,keys,base)
        write_json(OUT/(name+'.json'),new)
        if scene is None:
            return new
        for mode,head in zip(modes,[dict(base,reference=new['reference']),new]):
            traces={k:evaluate(v['frames'],head) for k,v in data.items()}
            level=max(z['two_stage'][0] for k in keys for t,z in traces[k] if t<data[k]['first']-3)
            for k,v in data.items():
                if k in keys:
                    continue
                def scores(kind):
                    return [dm.score(head['physical'],pa.fill(r['x'],head['reference']))
                            for r in v['rows'] if r['kind']==kind]
                p,q=scores('physical'),scores('social')
                auc=None
                if p and q:
                    diff=np.subtract.outer(p,q)
                    auc=float(np.mean((diff>0)+.5*(diff==0)))
                c=v['first']
                alerts=dm.emit([(t,z) for t,z in traces[k] if t<c],'two_stage',level)
                records.append(dict(key=k,scene=scene,mode=mode,rank=auc,
                    status=rec.m.prior.cohort.classify(c,next(iter(alerts),None))))
        if scene==1:
            write_csv(OUT/'ut.csv',records)
            result={}
            for mode in modes:
                rows=[r for r in records if r['mode']==mode]
                vals=[r['rank'] for r in rows if r['rank'] is not None]
                result[mode]=dict(n=len(vals),rank=float(np.mean(vals)),events=dict(Counter(r['status'] for r in rows)))
            write_json(OUT/'ut.json',result)
            print(result,flush=True)


def run():
    torch.set_num_threads(1)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),features=sha256(pa.__file__),
        prior=sha256(dt.OUT/'frozen.json'),inputs=sha256(dt.inp.UT/'hashes.json'),
        protocol='two scenes, then transfer with existing development calibration',exploratory=True))
    ut()


if __name__=='__main__':
    run()
