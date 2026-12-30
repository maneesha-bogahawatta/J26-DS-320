"""Replay frozen motion-order heads, original and shifted sampling independently."""
import torch
from src import arrow_motion as a, half_tick_audit as audit
from src.foundation_io import sha256,write_json,write_csv

OUT=a.OUT/'trial'
m,read,h=a.m,a.read,a.trial.h
MODES=('previous','arrow','posthoc')


def models():
    freeze=read(a.OUT/'freeze.json')
    plan=read(a.OUT/'plan.json')
    if freeze['plan']!=sha256(a.OUT/'plan.json') or plan['script']!=sha256(a.__file__) or (
        plan['alignment']!=sha256(a.f.__file__) or plan['network']!=sha256(m.__file__) or
        plan['order']!=sha256(a.order.__file__) or plan['hashes']!=sha256(a.f.cache.OUT/'hashes.json')):
        raise ValueError('Changed inputs')
    for i,(train,dev,held) in enumerate(plan['splits']):
        p=a.OUT/f'fold{i}.pt'
        if sha256(p)!=freeze['models'][p.name]:
            raise ValueError('Changed checkpoint')
        state=torch.load(p,map_location='cpu',weights_only=True)
        nets=[]
        for weights in state['models']:
            net=m.network()
            net.load_state_dict(weights)
            nets.append(net.eval())
        old,_,excluded=a.trial.model('consistent',i)
        if (state['train']!=train or state['dev']!=dev or excluded!=set(train+dev)
            or sha256(a.f.OUT/f'consistent_{i}.pt')!=state['reference']):
            raise ValueError('Fold drift')
        yield dict(arrow=nets,posthoc=old),state['levels'],excluded,held


def proposals(nets,level,data):
    x,t,novel=data
    z=a.predict(nets,x)
    if not torch.isfinite(z).all() or len(z)!=len(t) or len(t)!=len(novel):
        raise ValueError('Invalid predictions')
    return t[(z>level)&novel].tolist()


def run():
    torch.set_num_threads(1)
    heads=list(models())
    source=m.fc.sources()
    primary=m.load()
    histories=dict(h.s.rec.histories(primary))
    roster=read(h.OUT/'results.json')
    hashes=read(a.f.cache.OUT/'hashes.json')
    write_json(OUT/'plan.json',dict(script=sha256(__file__),model=sha256(a.OUT/'freeze.json'),
                                   roster=sha256(h.OUT/'results.json'),diagnostic_delays=[0,.2,.4]))
    rows=[]
    for r in roster:
        k,i,c=r['key'],r['fold'],r['contact']
        nets,levels,excluded,held=heads[i]
        if k in excluded or (c is not None and k not in held) or sha256(a.f.cache.OUT/(k+'.pt'))!=hashes[k]:
            raise ValueError('Contamination')
        x,t,contact,_=primary[k]
        if c!=contact:
            raise ValueError('Contact drift')
        data=dict(original=(x,t,torch.tensor([histories[k][v]['novel'] for v in t.tolist()],dtype=torch.bool)),
                  shifted=a.f.load(k,source[k]['digest']))
        for clock,values in data.items():
            if c is not None and (values[1]>=c).any():
                raise ValueError('Contact leakage')
            row=dict(key=k,contact=c,seconds=r['seconds'],clock=clock,fold=i,previous=r[clock])
            for mode in nets:
                times=proposals(nets[mode],levels[mode],values)
                row[mode+'_alone']=h.s.rec.merge(times)
                row[mode]=h.s.rec.merge(times,r[clock])
            rows.append(row)
    table=[]
    for mode in (*MODES,'arrow_alone','posthoc_alone'):
        for delay in (0.,.2,.4):
            hits=[]
            for clock in a.trial.CLOCKS:
                part=[r for r in rows if r['clock']==clock]
                if len({r['key'] for r in part})!=94 or len(part)!=94:
                    raise ValueError('Roster')
                hits.append({r['key'] for r in part if r['contact'] is not None and r[mode] and
                             h.cohort.classify(r['contact'],r[mode][0]+delay)=='timely'})
                table.append(dict(clock=clock,**audit.summarize(part,mode,delay)))
            for result in table[-2:]:
                result['stable']=len(hits[0]&hits[1])
                if delay==0:
                    print(mode,result['clock'],result['timely'],result['stable'],result['alarms'])
    write_json(OUT/'events.json',rows)
    write_csv(OUT/'summary.csv',table)


if __name__=='__main__':
    run()
