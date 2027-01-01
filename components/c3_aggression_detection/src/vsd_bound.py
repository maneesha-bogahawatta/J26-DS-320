"""Retrospective impossibility check only. Never export or use held-out cutoffs."""
import json
import numpy as np
from src.vsd_rank import OUT,fold,features,alarms
from src.foundation_io import write_json,sha256


def run():
    rows=json.loads((OUT/'index.json').read_text())['rows']
    report=[]
    for fit in json.loads((OUT/'fit.json').read_text())['fits']:
        peaks=[]
        unavailable=[]
        controls=[]
        for k,r in rows.items():
            if fold(r['group'])!=fit['test'] or r['ticks']<4:
                continue
            scores=features(np.load(OUT/(k+'.npy')))@fit['weights']
            if r['onset'] is None:
                controls.append(scores)
                continue
            lead=r['onset']-np.arange(4,len(scores)+4)
            inside=scores[(lead>=1)&(lead<=3)]
            if len(inside):
                peaks.append(max(inside))
            else:
                unavailable.append(k)
        if len(controls)!=1 or not peaks:
            raise ValueError('Unexpected fold')
        # Any strict threshold producing even one timely alert must be
        # below this maximum. Greedy fixed cooldown counts cannot decrease
        # when new crossing times are added.
        limit=np.nextafter(max(peaks),-np.inf)
        report.append(dict(fold=fit['test'],opportunities=len(peaks),no_opportunity=unavailable,
                           min_control_alarms=len(alarms(controls[0],limit))))
    write_json(OUT/'bound.json',dict(report=report,fit=sha256(OUT/'fit.json'),code=sha256(__file__)))
    print(report)


if __name__=='__main__':
    run()
