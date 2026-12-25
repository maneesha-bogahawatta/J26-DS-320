"""Verify every motion-region observation and first console alert on the demo."""
import csv
import ast
import math
from src import motion_tile_play as play
from src.foundation_io import sha256,write_json

m=play.m


def audit(trace,row):
    times=[float(q['t']) for q in trace]
    elapsed=[float(q['elapsed']) for q in trace]
    if (times[0]!=0 or any(not .39999<=b-a<=.6 for a,b in zip(times,times[1:]))
        or any(not math.isfinite(v) or v<t for v,t in zip(elapsed,times))
        or any(v>=w for v,w in zip(elapsed,elapsed[1:]))
        or [i for i,q in enumerate(trace) if q['alarm']=='True']!=[len(trace)-1]):
        raise ValueError('Invalid trace')
    values=[q for q in trace if q['score']]
    expected=[(t,v,p) for t,v,p in zip(row['times'],row['values'],row['xy'],strict=True) if t<=times[-1]]
    for q,(t,v,p) in zip(values,expected,strict=True):
        if float(q['t'])!=t or not math.isclose(float(q['score']),v,abs_tol=1e-5) or ast.literal_eval(q['xy'])!=p:
            raise ValueError('Observation drift')
        fired=v>row['level'] and max(float(q['reverse']),float(q['static']))<=0
        if fired!=(q['alarm']=='True'):
            raise ValueError('Decision mismatch')
    if not values or values[-1]!=trace[-1]:
        raise ValueError('Missing terminal evidence')
    return dict(ticks=len(times),eligible=len(values),contact=row['contact'],elapsed=elapsed[-1],
                frame=times[-1],lead=row['contact']-elapsed[-1])


def run():
    folder=m.OUT/'demo021'
    info=m.read(folder/'receipt.json')
    item=next(r for r in m.prior.cohort.schedule() if r['digest']==info['video'])
    row=next(r for r in m.read(m.OUT/'events.json') if r['key']==item['key'])
    if (item['fold']!=info['fold'] or row['fold']!=item['fold'] or abs(row['contact']-item['contact'])>1e-7
        or sha256(play.__file__)!=info['code'] or sha256(folder/'trace.csv')!=info['trace']
        or sha256(m.OUT/("fold%d.pt"%item['fold']))!=info['checkpoint'] or info['level']!=row['level']):
        raise ValueError('Identity drift')
    with (folder/'trace.csv').open() as f:
        result=audit(list(csv.DictReader(f)),row)
    write_json(folder/'audit.json',result)
    print(result)


if __name__=='__main__':
    run()
