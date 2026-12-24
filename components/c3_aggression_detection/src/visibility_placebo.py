"""Retrospective first-warning timing references conditional on who was warned."""
import numpy as np
from src import overlap_memory as om,crowd_paced as paced
from src.foundation_io import write_csv,write_json,read_csv,sha256

ROOT=paced.ROOT/'visibility_reference'


def probability(ticks,contact):
    if not ticks:
        raise ValueError('Empty time support')
    return sum(1<=contact-t<=3 for t in ticks)/len(ticks)


def distribution(ps):
    mass=np.array([1.])
    for p in ps:
        if not 0<=p<=1:
            raise ValueError('Invalid mass')
        mass=np.convolve(mass,[1-p,p])
    return mass


def opportunities(seq,contact):
    state=om.Evidence()
    pool={}
    for t,seg,boxes,_ in seq:
        if t>=contact:
            break
        support,_=state.step(t,seg,boxes)
        pool[t]=(support,min(3,len(boxes)))
    return pool


def main():
    file=paced.cp.cc.ROOT/'results.json'
    alarms=paced.read(file)
    delivered={r['key']:r for r in read_csv(paced.ROOT/'results.csv')}
    rows=[]
    for r in alarms:
        if r['cohort']!='fight':
            continue
        k,c=r['key'],r['contact']
        seq=om.em.tr.cached(k,set())
        pool=opportunities(seq,c)
        if not pool or c-max(pool)>.61:
            raise ValueError('Incomplete clock')
        t=next(iter(r['crowd']),None)
        observed=delivered[k]
        if (observed['frame_status']=='timely')!=(t is not None and 1<=c-t<=3):
            raise ValueError('Outcome drift')
        eligible=[u for u,(s,n) in pool.items() if s]
        matching=[] if t is None else [u for u in eligible if pool[u]==pool[t]]
        if t is not None and t not in matching:
            raise ValueError('Warning outside support '+k)
        lead=None if observed['status']!='timely' else float(observed['lead'])
        rows.append(dict(key=k,contact=c,t=t,correct=int(t is not None and 1<=c-t<=3),
            ticks=len(pool),eligible=len(eligible),target_support=sum(1<=c-u<=3 for u in eligible),
            matched=len(matching),uniform=probability(pool,c) if t is not None else 0.,
            supported=probability(eligible,c) if t is not None else 0.,
            matched_count=probability(matching,c) if t is not None else 0.,
            elapsed_slack=None if lead is None else min(lead-1,3-lead)))
    if len(rows)!=26:
        raise ValueError('Roster')
    hits=sum(r['correct'] for r in rows)
    table=[]
    for name in ['uniform','supported','matched_count']:
        ps=[r[name] for r in rows]
        dist=distribution(ps)
        table.append(dict(reference=name,actual=hits,expected=sum(ps),tail=float(dist[hits:].sum())))
    info=dict(code=sha256(__file__),input=sha256(file),diagnostic_only=True,
        supported_sources=sum(r['target_support']>0 for r in rows),
        robust={str(e):sum(r['elapsed_slack'] is not None and r['elapsed_slack']>=e for r in rows)
                for e in [0,.1,.25,.5,.75]})
    write_json(ROOT/'audit.json',info)
    write_csv(ROOT/'sources.csv',rows)
    write_csv(ROOT/'comparison.csv',table)
    print(info,table)


if __name__=='__main__':
    main()
