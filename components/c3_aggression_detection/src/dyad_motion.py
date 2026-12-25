"""Re-evaluate the learned interaction score against a stationary history of the same pair."""
import argparse
import numpy as np
from src import dyad_replay as dr
from src.foundation_io import sha256,write_json,write_csv

dm=dr.dm
read=dr.read
OUT=dr.ROOT/'motion'
MODES=('increment','corroborated')


def counterfactual(model,x):
    # History of stationary observations with both present-day poses retained.
    # A constant pair has zero relative velocity but nonzero proximity projections.
    still=x.copy()
    still[len(dm.df.STATIC):]=0.
    for col in ('projection','miss_distance'):
        still[dm.df.NAMES.index(col)]=still[dm.df.NAMES.index('close')]
    return dm.estimates(model,still)['two_stage']


def trace(frames,model):
    rows=[]
    last={}
    for f in frames:
        current={}
        best={m:(0.,None) for m in MODES}
        for key,(x,n) in f['pairs'].items():
            if n==0:
                continue
            observed=dm.estimates(model,x)['two_stage']
            idle=counterfactual(model,x)
            signed=observed-idle
            current[key]=signed,observed
            old,prior=last.get(key,(0.,0.))
            diff=max(0.,.5*(signed+old))
            for m,value in [('increment',diff),('corroborated',diff*.5*(observed+prior))]:
                if value>best[m][0]:
                    best[m]=(float(value),key)
        rows.append((f['t'],best))
        last=current
    return rows


def traces(ids,rows,more,head):
    result={}
    refs={p:read(p/'hashes.json') for p in (dr.inp.det.OUT,dr.OLD.extra.ROOT)}
    for k in sorted(ids):
        folder=dr.OLD.extra.ROOT if k in more else dr.inp.det.OUT
        p=folder/(k+'.npz')
        if sha256(p)!=refs[folder][k]:
            raise ValueError('Hash mismatch')
        with np.load(p,allow_pickle=False) as z:
            if not np.array_equal(rows[k]['times'],z['times']) or str(z['digest'])!=rows[k]['digest']:
                raise ValueError('Wrong source')
            result[k]=trace(dm.df.sequence(z),head)
    return result


def fit():
    model=dr.model()
    plan,rows,more=dr.plan_sources()
    dev=[dr.OLD.base.dt.partitions(plan,i)[1] for i in range(5)]
    write_json(OUT/'plan.json',dict(script=sha256(__file__),inputs=sha256(dr.ROOT/'plan.json'),
               heads=sha256(dr.study.OUT/'frozen.json'),primary='increment',variants=MODES,
               posthoc=True,development=dev,manual=False))
    data=traces(set().union(*dev),rows,more,model)
    levels={}
    for i,keys in enumerate(dev):
        labels={k:rows[k]['label']['contact_s'] for k in keys}
        levels[str(i)]={mode:dm.calibrate(data,mode,keys,labels) for mode in MODES}
    write_json(OUT/'levels.json',levels)
    write_json(OUT/'frozen.json',{k:sha256(OUT/k) for k in ('plan.json','levels.json')})


def evaluate():
    for k,v in read(OUT/'frozen.json').items():
        if sha256(OUT/k)!=v:
            raise ValueError('Drift')
    p=read(OUT/'plan.json')
    if p['script']!=sha256(__file__) or p['heads']!=sha256(dr.study.OUT/'frozen.json'):
        raise ValueError('Code drift')
    levels=read(OUT/'levels.json')
    plan,rows,more=dr.plan_sources()
    model=dr.model()
    data,extra=dr.rp.streams()
    ref={k for k,r in data.items() if dr.OLD.audit.outcome(r['row'])=='timely'}
    bank=traces(data,rows,more,model)
    modes={}
    ticks=[]
    for k,v in data.items():
        i=v['row']['fold']
        if k in p['development'][i]:
            raise ValueError('Dev overlap')
        for t,vals in bank[k]:
            ticks.append(dict(source=k,t=t,**{m:vals[m][0] for m in MODES}))
        for mode in MODES:
            alerts=dm.emit(bank[k],mode,levels[str(i)][mode]['level'])
            row=dr.OLD.teacher_replay.replay_row(v['row'],[alerts],lambda t:True)
            modes.setdefault(mode,[]).append(row)
    roster,_=dr.OLD.base.dt.b.split_plan()
    summary=[]
    for name,rr in modes.items():
        main=[r for r in rr if r['source'] not in extra]
        ext=[r for r in rr if r['source'] in extra]
        s=dr.OLD.audit.first_stats(main,ref)
        c=dr.OLD.base.dt.audit(main,plan,roster)
        if s['timely']!=c['timely'] or abs(sum(r['end_s']-r['start_s'] for r in ext)-1064)>1e-6:
            raise ValueError('Wrong exposure or results')
        n=sum(len(r['warnings']) for r in ext)
        summary.append(dict(method=name,timely=s['timely'],recall=s['recall'],premature=s['premature'],
               late=s['late'],silent=s['silent'],early_total=s['pre_window_alarms'],main=s['false_alarms'],
               per_hour=s['per_hour'],extra=n,extra_per_hour=n*3600/1064,delay_200ms=s['delay_hits']['200']))
    print(summary)
    write_csv(OUT/'clocks.csv',ticks)
    write_csv(OUT/'comparison.csv',summary)
    write_json(OUT/'results.json',dict(records=modes,summary=summary))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['fit','evaluate'])
    fit() if p.parse_args().stage=='fit' else evaluate()
