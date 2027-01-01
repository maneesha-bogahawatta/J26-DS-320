"""Paired-clock evaluation with frozen thresholds and a single branch per clock."""
from collections import Counter
import torch
from src import paired_tile_fit as f, motion_tile_order as order
from src.foundation_io import sha256,write_csv,write_json

m,read,h=f.m,f.read,f.cache.h
OUT=f.OUT/'trial'
MODES=('previous',*f.MODES)
CLOCKS=('original','shifted')


def model(mode,i):
    path=m.OUT/f'fold{i}.pt' if mode=='previous' else f.OUT/f'{mode}_{i}.pt'
    state=torch.load(path,map_location='cpu',weights_only=True)
    nets=[]
    for weights in state['models']:
        net=m.network()
        net.load_state_dict(weights)
        nets.append(net.eval())
    level=read(m.OUT/'background/levels.json')[i] if mode=='previous' else state['level']
    return nets,level,set(state['train']+state['dev'])


def infer(nets,level,data):
    x,t,novel=data
    z=m.predict(nets,x)
    if len(x)!=len(novel) or not torch.isfinite(z).all():
        raise ValueError('Invalid output')
    idx=torch.where(z>level)[0]
    rev=m.predict(nets,order.reverse(x[idx]))
    fixed=m.predict(nets,order.repeat(x[idx]))
    strict=idx[(rev<=0)&(fixed<=0)]
    return dict(raw=t[idx].tolist(),strict=t[strict].tolist(),motion=t[strict[novel[strict]]].tolist())


def status(row,clock,name):
    return h.cohort.classify(row['contact'],next(iter(row[clock][name]),None))


def report(rows):
    table=[]
    for mode in MODES:
        pos=[r for r in rows if r['mode']==mode and r['contact'] is not None]
        neg=[r for r in rows if r['mode']==mode and r['contact'] is None]
        if len(pos)!=26 or len(neg)!=68 or len({r['key'] for r in pos+neg})!=94:
            raise ValueError('Incomplete evaluation')
        hours=sum(r['seconds'] for r in neg)/3600
        for name in ['raw','strict','motion','combined']:
            stable=sum(all(status(r,c,name)=='timely' for c in CLOCKS) for r in pos)
            for c in CLOCKS:
                counts=Counter(status(r,c,name) for r in pos)
                n=sum(len(r[c][name]) for r in neg)
                table.append(dict(model=mode,branch=name,clock=c,stable=stable,
                    timely=counts['timely'],premature=counts['premature'],late=counts['late'],
                    silent=counts['no_precontact'],alarms=n,rate=n/hours))
    return table


def run():
    torch.set_num_threads(1)
    hashes=read(f.cache.OUT/'hashes.json')
    fitplan=read(f.OUT/'plan.json')
    if fitplan['code']!=sha256(f.__file__) or any(hashes[k]!=v for k,v in fitplan['training'].items()):
        raise ValueError('Training drift')
    source=m.fc.sources()
    primary=m.load()
    histories=dict(h.s.rec.histories(primary))
    old={r['key']:r for r in read(h.s.rec.OUT/'events.json') if r['assigned']}
    roster=read(h.OUT/'results.json')
    plan,_,_,labels=m.prior.fit.prepare()
    models={(mode,i):model(mode,i) for mode in MODES for i in range(5)}
    rows=[]
    for r in roster:
        k,i,c=r['key'],r['fold'],r['contact']
        if sha256(f.cache.OUT/(k+'.pt'))!=hashes[k] or old[k]['fold']!=i:
            raise ValueError('Clock provenance')
        train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
        if k in train+dev or (c is not None and (k not in held or abs(labels[k]-c)>1e-7)):
            raise ValueError('Fold mismatch')
        x,t,_,_=primary[k]
        features=dict(original=(x,t,torch.tensor([histories[k][v]['novel'] for v in t.tolist()],dtype=torch.bool)),
                      shifted=f.load(k,source[k]['digest']))
        previous=read(h.OUT/(k+'.json'))['trace']
        contrast=dict(original=old[k]['contrast'],shifted=[v['t'] for v in previous if v['contrast']])
        for mode in MODES:
            nets,level,excluded=models[mode,i]
            if excluded!=set(train+dev):
                raise ValueError('Training split drift')
            row=dict(key=k,mode=mode,fold=i,contact=c,seconds=r['seconds'])
            for clock,data in features.items():
                if c is not None and (data[1]>=c).any():
                    raise ValueError('Post-contact frame')
                signals=infer(nets,level,data)
                signals['combined']=signals['motion']+contrast[clock]
                row[clock]={name:h.s.rec.merge(ticks) for name,ticks in signals.items()}
                if mode=='previous' and row[clock]['combined']!=r[clock]:
                    raise ValueError(('Previous model mismatch',k,clock,row[clock]['combined'],r[clock]))
            rows.append(row)
    table=report(rows)
    write_json(OUT/'events.json',rows)
    write_csv(OUT/'summary.csv',table)
    for r in table:
        if r['branch']=='combined':
            print(r)


if __name__=='__main__':
    run()
