"""Fit an actor and forecast head after removing each training fight source."""
from pathlib import Path
import torch
from src import bout_forecast as bf, common_controls as common
from src.foundation_io import sha256,write_json

OUT=Path('outputs/omission_20261225')
d=bf.d


def prepare():
    _,plan,_,cache,_,_=d.dt.prepare()
    bank={k:(x,[a['t_s'] for a in ctx['records']]) for k,(ctx,_,x,_) in cache.items()}
    labels={k:v[3]['contact_s'] for k,v in cache.items()}
    return plan,cache,bank,labels


def train_one(train,dev,cache,bank,groups,hashes,labels):
    used,heads=d.student.learn(train,cache)
    m=dict(train=train,used=used,axis=heads['contrast'],change=True)
    cutoff,_=d.student.sp.calibrate(*d.student.predict(cache,dev,m))
    axes,seen=bf.fit(train,bank,groups,hashes,labels)
    level=max(bf.scores(bank[k][0],axes)[:,-1].max().item() for k in dev if labels[k] is None)
    return dict(actor=m['axis'].tolist(),threshold=cutoff,forecast=axes[:,-1].tolist(),level=level,
                actor_sources=used,forecast_sources=sorted(seen))


def run():
    torch.set_num_threads(1)
    plan,cache,bank,labels=prepare()
    groups=d.read(bf.bc.ROOT/'plan.json')['groups']
    hashes=d.read(bf.bc.ROOT/'hashes.json')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),agreement='at least two thirds',
        endpoint='actor or watch signal at primary proposal or one tick before, same scene',
        controls='all 68 for each head, plus assigned replay',test_unused=True,posthoc=True))
    for i in range(5):
        train,dev,held=d.dt.partitions(plan,i)
        a,f,_=common.pc.states(i)
        if train!=f['train'] or dev!=f['dev']:
            raise ValueError('Split drift')
        pos=[k for k in train if labels[k] is not None]
        if len(pos)!=len(a['refs']['positive']):
            raise ValueError('Reference count')
        rows=[]
        for j,omit in enumerate([None]+pos):
            fit=[k for k in train if k!=omit]
            if set(fit)&set(dev+held):
                raise ValueError('Data leakage')
            row=train_one(fit,dev,cache,bank,groups,hashes,labels)
            if omit in row['actor_sources']+row['forecast_sources']:
                raise ValueError('Omitted teacher')
            if j==0:
                h=a['heads']['contrast']
                if (not torch.equal(h['axis'],torch.tensor(row['actor'],dtype=torch.double)) or
                    not torch.equal(f['axes'][:,-1],torch.tensor(row['forecast'],dtype=torch.double)) or
                    h['level']!=row['threshold'] or abs(f['level'][-1].item()-row['level'])>1e-10):
                    raise ValueError('Full refit drift')
            rows.append(dict(drop=omit,rows=fit,**row))
        write_json(OUT/f'fold{i}.json',dict(rows=rows,dev=dev,held=held))
        print(i,len(pos),flush=True)


if __name__=='__main__':
    run()
