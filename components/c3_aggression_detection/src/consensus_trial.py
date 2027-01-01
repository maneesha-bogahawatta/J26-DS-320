"""CPU transfer with two-clock intersection supervision. Weak labels only."""
import numpy as np
import torch
from src import va30_alignment as a, uca_transfer_trial as u
from src.foundation_io import sha256,write_json,read_csv
tr,rec=u.tr,u.rec
OUT=a.OUT/'consensus'


def sample(x,t,segment,r):
    bounds=a.overlap(r['caption'],r['onset'])
    if bounds is None:
        return None
    low,high=bounds
    use=t<=high
    if not use.any():
        return None
    raw=torch.nn.functional.normalize(x[use].double())
    times=t[use]
    z,valid,_=tr.features(raw,segment[use].tolist(),times)
    keep=valid & torch.from_numpy(times>=low)
    if not keep.any():
        return None
    earlier=valid & torch.from_numpy(times<min(r['caption'],r['onset'])-4)
    return dict(context=raw.mean(0),uniform=z[keep].mean(0),earlier=z[earlier],
                times=times[keep.numpy()].tolist())


def train():
    roster=a.audit()
    old=a.read(u.OUT/'transport.json')
    normal=[]
    for k,h in a.read(u.bg.OUT/'hashes.json').items():
        if k not in old['negative']:
            continue
        path=u.bg.OUT/(k+'.npz')
        if sha256(path)!=h:
            raise ValueError('Control drift')
        with np.load(path) as z:
            normal.append(u.ot.example(torch.from_numpy(z['x']),z['ids']/float(z['fps']),z['segment'].tolist()))
    if len(normal)!=11:
        raise ValueError('Normal roster')
    positives={}
    for r in roster:
        if r['reason'] not in ('eligible','outside_fighting'):
            continue
        k=r['key']
        path=u.v.OUT/(k+'.npz')
        if k not in old['positive'] or sha256(path)!=a.read(a.INDEX)['rows'][k]['hash']:
            raise ValueError('Positive drift')
        with np.load(path) as z:
            item=sample(torch.from_numpy(z['x']),z['ids']/r['fps'],z['segment'],r)
            if item is not None:
                positives[k]=item
    models={}
    for name in ('fight','pooled'):
        pos={k:r for k,r in positives.items() if name=='pooled' or k.startswith('Fighting')}
        print(name,{k:v['times'] for k,v in pos.items()},flush=True)
        if len(pos)<3:
            continue
        w,mass=u.ot.train(list(pos.values()),normal,'transport')
        write_json(OUT/(name+'.json'),dict(ticks={k:v['times'] for k,v in pos.items()},
                   weights=w.tolist(),negative=old['negative'],mass=mass.tolist()))
        models[name]=w
    if not models:
        raise ValueError('No supported model')
    return models


def run():
    torch.set_num_threads(1)
    write_json(OUT/'protocol.json',dict(script=sha256(__file__),alignment=sha256(a.OUT/'alignment.csv'),
        reference=sha256(u.OUT/'events.json'),transport=sha256(u.ot.__file__),primary='fight',
        fallback='pooled',timing='intersection',calibration='same max normal as prior trial',experimental=True))
    models=train()
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache=u.features(bank)
    rows=a.read(u.OUT/'events.json')
    levels=[]
    for i in range(5):
        train_ids,dev,held=tr.fit.d.dt.partitions(plan,i)
        normal=[cache[k] for k in train_ids+dev if labels[k] is None]
        for k,h in a.read(tr.n.ns.OUT/'receipt.json').items():
            path=tr.n.ns.OUT/(k+'.npz')
            if sha256(path)!=h or k not in train_ids or labels[k] is not None:
                raise ValueError('Development overlap')
            with np.load(path) as z:
                normal.extend(tr.features(torch.from_numpy(x),[0]*len(x),np.arange(len(x))*.4) for x in z.values())
        level={n:max(float(tr.scores(part,w).max()) for part in normal) for n,w in models.items()}
        if not np.isfinite(list(level.values())).all():
            raise ValueError('Threshold')
        levels.append(level)
        for row in rows:
            if row['fold']!=i:
                continue
            k,c=row['key'],row['contact']
            t=bank[k][1]
            if k in train_ids+dev or (c is not None and (k not in held or max(t)>=c or c!=labels[k])):
                raise ValueError('Held roster')
            for n,w in models.items():
                row[n]=tr.alarms(tr.scores(cache[k],w).tolist(),t,level[n])
                row[n+'_union']=rec.merge(row['motion_only_guard'],row[n])
    results=rec.evaluate(rows,['V1','motion_only_guard','transport',*models,*[n+'_union' for n in models]])
    write_json(OUT/'events.json',rows)
    write_json(OUT/'results.json',dict(levels=levels,results=results))
    print(results)


if __name__=='__main__':
    run()
