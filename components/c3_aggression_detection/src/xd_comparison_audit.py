"""Reconcile external counts and exact sample overlap without fitting."""
import json
import math
import hashlib
import numpy as np
from src.xd_external_inputs import OUT
from src.raw_trial_inputs import ROOT
from src.foundation_io import write_json


def read(path):
    return json.loads(path.read_text())


def fingerprint(path):
    with np.load(path, allow_pickle=False) as sample:
        return hashlib.sha256(sample['frames'].tobytes()).hexdigest()


def verify(records, roster):
    db={r['source']:r for r in records}
    if len(db)!=len(records) or set(db)!=set(roster):
        raise ValueError('Unmatched comparison')
    hits=0
    alarms=0
    duration=0.
    positives=0
    affected=0
    for key,row in db.items():
        item=roster[key]
        t=item['onset']
        if row['proxy_time_s']!=t or row['start_s']!=0 or row['end_s']!=item['end']:
            raise ValueError('Time mismatch')
        w=row['warnings']
        if sorted(set(w))!=w or any(not 0<=v<item['end'] for v in w):
            raise ValueError('Invalid times')
        if t is None:
            duration+=item['end']
            alarms+=len(w)
            affected+=int(bool(w))
        else:
            positives+=1
            hits+=int(bool(w) and 1-1e-8<=t-w[0]<=3+1e-8)
    recall=hits/positives
    rate=3600*alarms/duration
    return dict(events=positives,timely=hits,recall=recall,false_alarms=alarms,
                control_seconds=duration,per_hour=rate,controls_with_alarms=affected,
                target_met=recall>.1333 and rate<2.29)


def run():
    roster={r['key']:r for r in read(OUT/'external.json')}
    prior={fingerprint(ROOT/'samples'/(r['key']+'.npz')) for r in read(ROOT/'plan.json')['rows']
           if r['role'] in ('fit','dev')}
    samples=[fingerprint(OUT/'samples'/(k+'.npz')) for k in roster]
    summary=dict(exact_sample_overlap=len(prior.intersection(samples)),
                 repeated_external_samples=len(samples)-len(set(samples)),models={})
    for name,model in read(OUT/'comparison.json')['models'].items():
        check=verify(model['records'],roster)
        for k in ('events','timely','recall','control_seconds','per_hour','false_alarms'):
            if not math.isclose(check[k],model['summary'][k]):
                raise ValueError('Recount mismatch')
        summary['models'][name]=check
    print(summary)
    write_json(OUT/'audit.json',summary)


if __name__=='__main__':
    run()
