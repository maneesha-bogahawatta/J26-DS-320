"""Fold-local RGB-only rescue alongside archived visual alerts. Research replay."""
from pathlib import Path
import numpy as np
import torch
from src import rgb_rescue as rr, crowd_confirmation as cc, dyad_replay as dr, delivery_train as d
from src.foundation_io import sha256,write_json,write_csv

OUT=Path('outputs/rgb_rescue_20261225')
NAMES=('person','shifted','contrast')


def pose(k,folder,times):
    p=folder/(k+'.npz')
    if sha256(p)!=d.read(folder/'hashes.json')[k]:
        raise ValueError('Changed pose')
    with np.load(p) as z:
        if str(z['weights'])!=dr.inp.det.SHA or not np.array_equal(z['times'],times):
            raise ValueError('Clock or detector '+k)
        off=z['offsets']
        return [(int(c),zobs) for c,zobs in zip(z['segment'],np.split(z['observed'],off[1:-1]),strict=True)]


def replay(k,bank,folder,axes):
    x,times=bank[k]
    s=rr.Stream(axes)
    return [s.step(t,c,b,v) for (c,b),v,t in zip(pose(k,folder,times),x.numpy(),times,strict=True)]


def fit(train,cache,bank):
    teacher=d.student.teacher.OUT
    receipt=d.read(teacher/'receipt.json')['sources']
    examples={}
    for k in train:
        if cache[k][3]['contact_s'] is None or not receipt[k]['n']:
            continue
        p=teacher/(k+'.npz')
        if sha256(p)!=receipt[k]['sha']:
            raise ValueError('Teacher drift')
        tr=replay(k,bank,dr.inp.det.OUT,np.zeros((1,512)))
        times=np.array(bank[k][1])
        fps=float(np.load(dr.inp.det.OUT/(k+'.npz'))['fps'])
        with np.load(p) as z:
            ix=np.searchsorted(times,z['ids']/fps,side='right')-1
            keep=[i for i,j in enumerate(ix) if j>=0 and tr[j][0]]
            if keep:
                examples[k]=rr.directions(z['x'][keep].astype(float))
    return rr.unit(np.mean(list(examples.values()),axis=0)),sorted(examples)


def run():
    torch.set_num_threads(1)
    _,plan,_,cache,_,_=d.dt.prepare()
    bank=d.backgrounds()
    for k,(ctx,_,x,_) in cache.items():
        bank[k]=(x,[a['t_s'] for a in ctx['records']])
    records=d.read(cc.ROOT/'results.json')
    folds={r['key']:r['fold'] for r in d.read(cc.trial.ROOT/'results.json')}
    ref=cc.ROOT/'results.json'
    write_json(OUT/'plan.json',dict(code=sha256(__file__),stream=sha256(rr.__file__),baseline=sha256(ref),
        primary='contrast',control='shifted',level='maximum missing-pair development control',cooldown=5))
    rows=[]
    for i in range(5):
        train,dev,held=d.dt.partitions(plan,i)
        axes,used=fit(train,cache,bank)
        controls=[k for k in dev if cache[k][3]['contact_s'] is None]
        levels=np.max([s for k in controls for _,s in replay(k,bank,dr.inp.det.OUT,axes) if s is not None],axis=0)
        write_json(OUT/f'fold{i}.json',dict(axes=axes.tolist(),levels=levels.tolist(),used=used,controls=controls))
        print(i,len(used),levels,flush=True)
        for r in records:
            if r['cohort'] not in ('fight','main','extra','fresh'):
                continue
            k=r['key']
            if folds[k]!=i:
                continue
            if k in train+dev or (k in cache and k not in held):
                raise ValueError('Split drift')
            folder={'fresh':cc.ROOT/'restarts/pose','extra':dr.OLD.extra.ROOT}.get(r['cohort'],dr.inp.det.OUT)
            tr=replay(k,bank,folder,axes)
            times=bank[k][1]
            if not set(r['crowd'])<=set(times) or (r['contact'] and max(times)>=r['contact']):
                raise ValueError('Clock drift')
            result=dict(key=k,fold=i,seconds=r['seconds'],contact=r['contact'],crowd=r['crowd'],
                        available=sum(s is not None for _,s in tr),
                        opportunity=any(s is not None and r['contact'] and 1<=r['contact']-t<=3
                                        for t,(_,s) in zip(times,tr,strict=True)))
            for j,name in enumerate(NAMES):
                scores=[None if s is None else s[j] for _,s in tr]
                result[name]=rr.emit(times,scores,levels[j])
                result[name+'_union']=rr.emit(times,scores,levels[j],r['crowd'])
            rows.append(result)
    pos=[r for r in rows if r['contact'] is not None]
    neg=[r for r in rows if r['contact'] is None]
    if (len(pos),len(neg),len(set(r['key'] for r in rows)))!=(26,68,94):
        raise ValueError('Cohort drift')
    summary=[]
    for name in ['crowd',*NAMES,*[m+'_union' for m in NAMES]]:
        leads=[r['contact']-r[name][0] for r in pos if r[name]]
        n=sum(len(r[name]) for r in neg)
        summary.append(dict(method=name,hits=sum(1<=l<=3 for l in leads),early=sum(l>3 for l in leads),
                            late=sum(l<1 for l in leads),silent=26-len(leads),alarms=n,
                            rate=3600*n/sum(r['seconds'] for r in neg)))
    write_json(OUT/'events.json',rows)
    write_csv(OUT/'summary.csv',summary)
    print(sum(r['opportunity'] for r in pos),(OUT/'summary.csv').read_text())


if __name__=='__main__':
    run()
