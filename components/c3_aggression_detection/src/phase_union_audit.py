"""Replay both clocks concurrently. Never choose a preferred phase per source."""
import csv
from pathlib import Path
import json
import math
from src.foundation_io import sha256,write_json,write_csv

ROOT=Path('outputs/phase_controls_20261225')
PRIMARY=Path('outputs/phase_confirm_20261225')
V1=Path('outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/paired_v1/paired.csv')
POLICIES=('primary','shifted','either')


def merge(a,b):
    # Standard five-second refractory period after a console warning.
    times=[]
    for t in sorted(a+b):
        if not math.isfinite(t) or t<0:
            raise ValueError('Invalid time')
        if not times or t-times[-1]>=5-1e-9:
            times.append(t)
    return times


def rate_upper(n,hours):
    # One-sided 95% Poisson upper confidence limit assuming constant rate.
    lo,hi=0.,100.
    for _ in range(60):
        mid=(lo+hi)/2
        cdf=math.exp(-mid)*sum(mid**j/math.factorial(j) for j in range(n+1))
        if cdf<.05:
            hi=mid
        else:
            lo=mid
    return hi/hours


def paired(a,b):
    wins=sum(x and not y for x,y in zip(a,b,strict=True))
    losses=sum(y and not x for x,y in zip(a,b,strict=True))
    n=wins+losses
    two=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    return dict(wins=wins,losses=losses,nominal_sign_p=two)


def positives():
    with (PRIMARY/'stress.csv').open() as f:
        shifted={r['key']:r for r in csv.DictReader(f)}
    with V1.open() as f:
        ref={r['key']:r for r in csv.DictReader(f)}
    rows=[]
    for r in json.loads((PRIMARY/'recount.json').read_text())['rows']:
        k=r['key']
        c=r['contact']
        if c is None:
            continue
        x=shifted[k]
        if x['reason']=='unresolved' or abs(float(ref[k]['contact'])-c)>1e-7:
            raise ValueError('Unresolved timing')
        a=r['delayed']
        b=[float(x['alarm'])] if x['alarm'] else []
        # First-event comparison only. Later shifted proposals are unnecessary.
        row=dict(key=k,contact=c,v1=ref[k]['frozen_frame_status']=='timely')
        for mode,ts in zip(POLICIES,(a,b,merge(a,b)),strict=True):
            row[mode]=ts[0] if ts else None
            row[mode+'_hit']=bool(ts and 1<=c-ts[0]<=3)
        rows.append(row)
    if len(rows)!=26 or len({r['key'] for r in rows})!=26:
        raise ValueError('Population')
    return rows


def run():
    controls=ROOT/'alarms/events.json'
    neg=json.loads(controls.read_text())
    pos=positives()
    old={r['key']:r for r in json.loads((PRIMARY/'recount.json').read_text())['rows'] if r['contact'] is None}
    if len(neg)!=68 or set(old)!={r['key'] for r in neg}:
        raise ValueError('Missing sources')
    alarms=[]
    for r in neg:
        a=old[r['key']]['delayed']
        b=r['delayed']
        if a!=r['original'] or r['seconds']!=old[r['key']]['seconds']:
            raise ValueError('Exposure drift')
        alarms.append(dict(key=r['key'],primary=a,shifted=b,either=merge(a,b)))
    hours=sum(r['seconds'] for r in neg)/3600
    summary=[]
    for mode in POLICIES:
        hits=[r[mode+'_hit'] for r in pos]
        n=sum(len(r[mode]) for r in alarms)
        summary.append(dict(mode=mode,hits=sum(hits),premature=sum(r[mode] is not None and r['contact']-r[mode]>3 for r in pos),
                         alarms=n,hours=hours,rate=n/hours,poisson_upper=rate_upper(n,hours),
                         **paired(hits,[r['v1'] for r in pos])))
    write_json(ROOT/'both.json',dict(alarms=alarms,code=sha256(__file__),inputs=[sha256(p) for p in
                      (PRIMARY/'recount.json',PRIMARY/'stress.csv',V1,controls)]))
    write_csv(ROOT/'first.csv',pos)
    write_csv(ROOT/'both.csv',summary)
    print(summary)


if __name__=='__main__':
    run()
