"""First-warning event metrics and separate per-decision ranking metrics."""
from pathlib import Path
import json
import numpy as np

OUT = Path('outputs/phase6_evaluation_v1')
METHODS = ('V1','motion_only_guard','matched','relative')


def ranking(labels, scores):
    y = np.asarray(labels, int)
    s = np.asarray(scores, float)
    if y.shape != s.shape or not np.isfinite(s).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Invalid binary ranking data')
    pos = int(y.sum())
    neg = len(y)-pos
    if not pos or not neg:
        raise ValueError('Both classes required')
    ix = np.argsort(-s,kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(s[ix])),len(y)-1]
    tp = y[ix].cumsum()[ends]
    fp = ends+1-tp
    recall = np.r_[0.,tp/pos]
    fpr = np.r_[0.,fp/neg]
    auc = np.sum(np.diff(fpr)*(recall[1:]+recall[:-1])*.5)
    ap = np.sum(np.diff(recall)*tp/(tp+fp))
    return dict(positive=pos,negative=neg,auroc=float(auc),ap=float(ap))


def event(rows, name):
    fights = [r for r in rows if r['contact'] is not None]
    ctrl = [r for r in rows if r['contact'] is None]
    leads = {r['key']:r['contact']-r['alarms'][name][0] for r in fights if r['alarms'][name]}
    hits = {k:v for k,v in leads.items() if 1<=v<=3}
    n = len(hits)
    false = sum(len(r['alarms'][name]) for r in ctrl)
    predicted = len(leads)+false
    exposure = sum(r['seconds'] for r in ctrl)/3600
    # Placebo contact moved five seconds earlier. Require >=4 s prior footage.
    eligible = [r for r in fights if r['contact']>=9]
    placebo = [leads.get(r['key'],-1) for r in eligible]
    return dict(timely=n, early=sum(v>3 for v in leads.values()),late=sum(v<1 for v in leads.values()),
                silent=len(fights)-len(leads),lead_s=hits,all_leads=leads,
                precision=n/predicted if predicted else None, recall=n/len(fights),
                f1=2*n/(len(fights)+predicted),false=false,hours=exposure,rate=false/exposure,
                placebo=dict(eligible=len(eligible),actual=sum(1<=v<=3 for v in placebo),
                             earlier=sum(6<=v<=8 for v in placebo)))


def windows(rows,name):
    y,z = [],[]
    missing = missing_pos = 0
    for r in rows:
        for t,v in zip(r['times'],r['scores'][name],strict=True):
            lead = r['contact']-t if r['contact'] is not None else float('inf')
            if lead<1:
                continue
            if v is None:
                missing+=1
                missing_pos+=int(lead<=3)
                continue
            y.append(int(lead<=3))
            z.append(v)
    return dict(**ranking(y,z), excluded=missing, excluded_positive=missing_pos)


def main():
    from src.foundation_io import write_json,sha256
    replay = json.loads((OUT/'scores.json').read_text())
    rows = replay['rows']
    if len({r['key'] for r in rows})!=94 or len(rows)!=94 or replay['replayed']!=366:
        raise ValueError('Incomplete replay')
    events = {m:event(rows,m) for m in METHODS}
    groups = {}
    for r in rows:
        if r['contact'] is None:
            groups.setdefault(r['key'].split('_')[0],[]).append(r)
    cohorts = {}
    for group,records in groups.items():
        cohorts[group] = dict(n=len(records),seconds=sum(r['seconds'] for r in records),
                              counts={m:sum(len(r['alarms'][m]) for r in records) for m in METHODS})
    result = dict(events=events,controls=cohorts,
                  windows={m:windows(rows,m) for m in ('matched','relative')},
                  code=sha256(__file__), input_hash=sha256(OUT/'scores.json'))
    write_json(OUT/'metrics.json',result)
    print(result)


if __name__=='__main__':
    main()
