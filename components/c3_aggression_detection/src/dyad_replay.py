"""Causal pair transfer. Calibration and evaluation are separate, immutable stages."""
import argparse
from pathlib import Path
import numpy as np
from src import dyad_trial as study, interaction_adapt as prior
from src.foundation_io import sha256,write_json,write_csv

dm=study.dm
inp=study.inp
read=study.read
rp=prior.rp
ROOT=inp.ROOT/'contact'
OLD=rp.trial


def plan_sources():
    inp_plan=read(OLD.ROOT/'protocol.json')['plan']
    rows={r['key']:r for r in read(inp.det.OUT/'sources.json')['sources'] if r['role'] not in ('proxy','walk')}
    more={r['key']:r for r in read(OLD.extra.extra.OUT/'protocol.json')['inputs']}
    if set(rows)&set(more) or len(more)!=29:
        raise ValueError('Control drift')
    rows.update(more)
    used=set(read(inp.iv.ROOT/'ut/plan.json')['source'].values())
    if used&{r['digest'] for r in rows.values()} or len({r['digest'] for r in rows.values()})!=len(rows):
        raise ValueError('Duplicate or training contamination')
    return inp_plan,rows,more


def model():
    for n,h in read(study.OUT/'frozen.json').items():
        if sha256(study.OUT/n)!=h:
            raise ValueError('Training output drift')
    p=read(study.OUT/'plan.json')
    if p['features']!=sha256(dm.df.__file__) or p['model']!=sha256(dm.__file__):
        raise ValueError('Model implementation drift')
    m=read(study.OUT/'all.json')
    if set(m['train'])!={f'seq{i}' for i in range(1,21)}:
        raise ValueError('Train IDs')
    return m


def run_sequence(k,r,folder,h,head):
    p=folder/(k+'.npz')
    if sha256(p)!=h:
        raise ValueError('Changed observations')
    with np.load(p,allow_pickle=False) as z:
        if str(z['digest'])!=r['digest'] or not np.array_equal(z['times'],r['times']) or str(z['weights'])!=inp.det.SHA:
            raise ValueError('Invalid source')
        frames=dm.df.sequence(z)
    trace=dm.trace(frames,head)
    return trace


def observations(ids,rows,more,m):
    bank={}
    hashes={d:read(d/'hashes.json') for d in (inp.det.OUT,OLD.extra.ROOT)}
    for i,k in enumerate(sorted(ids)):
        d=OLD.extra.ROOT if k in more else inp.det.OUT
        bank[k]=run_sequence(k,rows[k],d,hashes[d][k],m)
        if i%10==9:
            print(i+1,'of',len(ids),flush=True)
    return bank


def fit():
    head=model()
    plan,rows,more=plan_sources()
    dev=[OLD.base.dt.partitions(plan,i)[1] for i in range(5)]
    write_json(ROOT/'plan.json',dict(script=sha256(__file__),training=sha256(study.OUT/'frozen.json'),
        reference=sha256(OLD.ROOT/'protocol.json'),primary='two_stage',variants=dm.MODES,development=dev,
        secondary='use combined_guard only if no linked pair now or in previous sample of same shot',
        combined=sha256(prior.ROOT/'results.json'),test_unused=True))
    ids=set().union(*dev)
    bank=observations(ids,rows,more,head)
    levels={}
    for i,keys in enumerate(dev):
        labels={k:rows[k]['label']['contact_s'] for k in keys}
        levels[str(i)]={name:dm.calibrate(bank,name,keys,labels) for name in dm.MODES}
    write_json(ROOT/'levels.json',levels)
    write_json(ROOT/'frozen.json',{k:sha256(ROOT/k) for k in ('plan.json','levels.json')})
    print('two_stage calibration',[r['two_stage'] for r in levels.values()])


def combine(trace,mode,warnings,other,segments):
    by_time={t:i for i,(t,_) in enumerate(trace)}
    keep=list(warnings)
    for t in other:
        i=by_time[t]
        indices=[i]
        if i and t-trace[i-1][0]<=.65 and segments[i-1]==segments[i]:
            indices.append(i-1)
        if all(trace[j][1][mode][1] is None for j in indices):
            keep.append(t)
    return sorted(set(keep))


def evaluate():
    freeze=read(ROOT/'frozen.json')
    for n,h in freeze.items():
        if sha256(ROOT/n)!=h:
            raise ValueError('Changed thresholds')
    receipt=read(ROOT/'plan.json')
    if receipt['script']!=sha256(__file__) or receipt['training']!=sha256(study.OUT/'frozen.json') or (
       receipt['reference']!=sha256(OLD.ROOT/'protocol.json') or receipt['combined']!=sha256(prior.ROOT/'results.json')):
        raise ValueError('Protocol drift')
    plan,rows,more=plan_sources()
    head=model()
    base={r['source']:r for r in read(prior.ROOT/'results.json')['records']['combined_guard']}
    levels=read(ROOT/'levels.json')
    original,extra=rp.streams()
    if set(base)!=set(original) or extra!=set(more):
        raise ValueError('Roster drift')
    bank=observations(base,rows,more,head)
    modes={}
    clocks=[]
    for k,r in base.items():
        i=r['fold']
        tr=bank[k]
        _,dev,held=OLD.base.dt.partitions(plan,i)
        if dev!=receipt['development'][i] or k in dev or not (k in held or (i==0 and k in extra)):
            raise ValueError('Calibration overlap')
        folder=OLD.extra.ROOT if k in extra else inp.det.OUT
        with np.load(folder/(k+'.npz'),allow_pickle=False) as z:
            segments=z['segment']
        for t,v in tr:
            pair=v['two_stage'][1]
            clocks.append(dict(source=k,t=t,track_a=pair[0] if pair else None,track_b=pair[1] if pair else None,
                               **{n:v[n][0] for n in dm.MODES}))
        for name in dm.MODES:
            emitted=dm.emit(tr,name,levels[str(i)][name]['level'])
            both=combine(tr,name,emitted,r['warnings'],segments)
            for tag,alerts in [(name,emitted),(name+'_fallback',both)]:
                out=OLD.teacher_replay.replay_row(r,[alerts],lambda t:True)
                modes.setdefault(tag,[]).append(out)
    roster,_=OLD.base.dt.b.split_plan()
    ref={k for k,r in original.items() if OLD.audit.outcome(r['row'])=='timely'}
    table=[]
    for name,rr in modes.items():
        main=[r for r in rr if r['source'] not in extra]
        ext=[r for r in rr if r['source'] in extra]
        s=OLD.audit.first_stats(main,ref)
        check=OLD.base.dt.audit(main,plan,roster)
        if check['timely']!=s['timely'] or abs(sum(r['end_s']-r['start_s'] for r in ext)-1064)>1e-6:
            raise ValueError('Exposure or recount')
        n=sum(len(r['warnings']) for r in ext)
        table.append(dict(method=name,timely=s['timely'],recall=s['recall'],premature=s['premature'],
               late=s['late'],silent=s['silent'],early_total=s['pre_window_alarms'],main=s['false_alarms'],
               per_hour=s['per_hour'],extra=n,extra_per_hour=n*3600/1064,delay_200ms=s['delay_hits']['200']))
        print(name,s['timely'],s['premature'],s['pre_window_alarms'],s['false_alarms'],n,s['delay_hits']['200'])
    write_csv(ROOT/'clocks.csv',clocks)
    write_csv(ROOT/'comparison.csv',table)
    write_json(ROOT/'results.json',dict(records=modes,summary=table))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['fit','evaluate'])
    fit() if p.parse_args().stage=='fit' else evaluate()
