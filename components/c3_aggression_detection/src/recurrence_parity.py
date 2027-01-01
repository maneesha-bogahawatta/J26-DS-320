"""Audit the paced camera-motion stream against cached development features."""
import csv
import math
import numpy as np
import torch
from src import recurrence_delivery as d
from src.foundation_io import sha256,write_csv

rec=d.rp.rec
m=rec.m


def check(rows,times,offline,history):
    if len(rows)<1:
        raise ValueError('No trace')
    maxdiff=0.
    n=0
    for j,q in enumerate(rows):
        t=float(q['t'])
        if j>=len(times) or t!=times[j]:
            raise ValueError('Unexpected sample clock')
        h=history[t]
        if (h is None)!=(not q['score']) or (h is None)!=(t not in offline):
            raise ValueError('Validity mismatch')
        if h is None:
            if q['novel']=='True' or q['branch']=='motion':
                raise ValueError('Unsupported alarm')
            continue
        if (q['novel']=='True')!=h['novel']:
            raise ValueError('Recurrence drift')
        values=[(float(q['score']),offline[t]),(float(q['energy']),h['energy'])]
        if h['similarity'] is not None:
            values.append((float(q['similarity']),h['similarity']))
        for a,b in values:
            if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>1e-4:
                raise ValueError(('Feature drift',j,t,a,b))
            maxdiff=max(maxdiff,abs(a-b))
        n+=1
    return n,maxdiff


def main():
    torch.set_num_threads(1)
    info=m.read(d.OUT/'plan.json')
    if info['code']!=sha256(d.__file__) or info['player']!=sha256(d.rp.__file__):
        raise ValueError('Code changed')
    records={r['key']:r for r in m.read(m.OUT/'events.json') if r['contact'] is not None}
    sources=m.fc.sources()
    histories=dict(rec.histories({k:v for k,v in m.load().items() if k in records}))
    report=[]
    for item in info['schedule']:
        k=item['key']
        folder=d.OUT/k
        receipt=m.read(folder/'receipt.json')
        path=folder/'trace.csv'
        if (receipt['video']!=item['digest'] or receipt['trace']!=sha256(path)
            or receipt['hashes']['rule']!=sha256(rec.__file__)):
            raise ValueError('Stale replay')
        with path.open(encoding='utf-8-sig') as f:
            rows=[q for q in csv.DictReader(f) if float(q['t'])<item['contact']]
        offline=dict(zip(records[k]['times'],records[k]['values'],strict=True))
        valid,error=check(rows,sources[k]['times'],offline,histories[k])
        report.append(dict(key=k,ticks=len(rows),valid=valid,maxdiff=error))
    if len(report)!=26:
        raise ValueError('Missing source')
    write_csv(d.OUT/'parity.csv',report)
    print(sum(r['ticks'] for r in report),sum(r['valid'] for r in report),max(r['maxdiff'] for r in report))


if __name__=='__main__':
    main()
