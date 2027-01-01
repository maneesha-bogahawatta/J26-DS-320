"""Descriptive within-recording timing placebo. No model fitting or selection."""
import math
import json
from pathlib import Path
import numpy as np
from src.semantic_frames import ROOT,write_json


def chance(times,duration):
    """Uniformly shift the entire alarm train round a circle, count first only."""
    if not times:
        return 0.
    if duration<3 or sorted(set(times))!=times or not 0<=times[0]<=times[-1]<duration:
        raise ValueError('Invalid alarm history')
    # The distance from a random origin to the next alarm is uniform
    # within each circular gap, with gap selection proportional to length.
    gaps=np.diff(times+[duration+times[0]])
    lo,hi=duration-3,duration-1
    return float(np.clip(gaps-lo,0.,hi-lo).sum()/duration)


def summarize(rows):
    events=[r for r in rows if r['contact_s'] is not None]
    if len(events)!=26:
        raise ValueError('All recordings required')
    mass=np.array([1.])
    hits=stable=0
    leads={}
    folds=[0]*5
    for r in events:
        if r['start_s']!=0 or r['contact_s']!=r['end_s']:
            raise ValueError('Expected a full prefix')
        p=chance(r['warnings'],r['contact_s'])
        mass=np.convolve(mass,[1-p,p])
        if r['warnings']:
            lead=r['contact_s']-r['warnings'][0]
            if 1<=lead<=3:
                leads[r['source']]=lead
                hits+=1
                folds[r['fold']]+=1
                stable+=int(1.1<=lead<=2.9)
    return dict(timely=hits,folds=folds,leads=leads,interior_hits=stable,
                expected_hits_if_shifted=float(mass@np.arange(len(mass))),
                phase_tail=float(mass[hits:].sum()))


def run():
    records={}
    for folder in [Path('outputs/interval_transfer_20261219'),ROOT/'study']:
        data=json.loads((folder/'comparison.json').read_text())
        for k,rr in data['records'].items():
            key='V1' if k=='V1' else folder.name+'_'+k
            s=summarize(rr)
            if key in records and records[key]!=s:
                raise ValueError('Reference disagreement')
            records[key]=s
            if s['timely']!=data['summary'][k]['timely']:
                raise ValueError('Hit mismatch')
            print(key,s)
    write_json(ROOT/'phase.json',records)


if __name__=='__main__':
    run()
