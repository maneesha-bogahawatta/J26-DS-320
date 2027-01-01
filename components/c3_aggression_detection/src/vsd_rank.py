"""Group-held-out audio event anticipation. VSD marks sound events, not first contact."""
import json
import numpy as np
from src.vsd_prefix import OUT
from src.foundation_io import write_csv,write_json,sha256


def fold(group):
    return (int(group.split('_')[1])-1)%4


def features(emb):
    z = emb.astype(float)
    z /= np.maximum(1e-8,np.linalg.norm(z,axis=1,keepdims=True))
    # Decision t uses only the last two seconds and the two seconds before them.
    a = (z[3:]+z[2:-1])/2
    b = (z[1:-2]+z[:-3])/2
    return np.hstack([a,a-b])


def contrast(x,onset):
    lead = onset - np.arange(4,len(x)+4)
    target = x[(lead>=1)&(lead<=3)]
    prior = x[(lead>3)&(lead<=7)]
    if len(target) and len(prior):
        return target.mean(0)-prior.mean(0)


def train(rows,arrays,test):
    groups = {}
    for k,r in rows.items():
        if fold(r['group'])==test or r['onset'] is None or k not in arrays:
            continue
        d = contrast(arrays[k],r['onset'])
        if d is not None:
            groups.setdefault(r['group'],[]).append(d)
    # Each parent gets equal weight regardless of segment count.
    d = np.stack([np.mean(g,axis=0) for g in groups.values()])
    w = d.T @ np.linalg.solve(d@d.T+np.eye(len(d)),np.ones(len(d)))
    controls = [arrays[k]@w for k,r in rows.items()
                if r['onset'] is None and fold(r['group'])!=test]
    if len(controls)!=3:
        raise ValueError('Expected three calibration sources')
    # Fixed conservative comparator: exceed the largest training-control score.
    return w,max(float(c.max()) for c in controls),sorted(groups)


def alarms(scores,threshold):
    times = []
    for t,s in enumerate(scores,4):
        if s>threshold and (not times or t-times[-1]>=10):
            times.append(t)
    return times


def classify(t,onset):
    if t is None:
        return 'silent'
    lead = onset-t
    return 'early' if lead>3 else ('late' if lead<1 else 'timely')


def run():
    rows = json.loads((OUT/'index.json').read_text())['rows']
    if len(set(r['sha256'] for r in rows.values()))!=len(rows):
        raise ValueError('Identical files')
    arrays = {}
    for k,r in rows.items():
        if r['ticks']>=4:
            emb = np.load(OUT/(k+'.npy'),allow_pickle=False)
            if emb.shape!=(r['ticks'],1024) or abs(r['seconds']-r['duration'])>1:
                raise ValueError(k)
            arrays[k] = features(emb)
    events = []
    fits = []
    for test in range(4):
        w,threshold,groups = train(rows,arrays,test)
        fits.append(dict(test=test,threshold=threshold,groups=groups,weights=w.tolist()))
        for k,x in arrays.items():
            r = rows[k]
            if fold(r['group'])!=test:
                continue
            ts = alarms(x@w,threshold)
            onset = r['onset']
            first = ts[0] if ts else None
            d = None if onset is None else contrast(x,onset)
            events.append(dict(key=k,group=r['group'],fold=test,onset=onset,
                               first=first,alarms=len(ts),seconds=len(x),
                               status='control' if onset is None else classify(first,onset),
                               margin=None if d is None else float(d@w)))
    neg = [e for e in events if e['status']=='control']
    pos = [e for e in events if e['status']!='control']
    paired = [e['margin'] for e in pos if e['margin'] is not None]
    stats = {s:sum(e['status']==s for e in pos) for s in ('timely','early','late','silent')}
    seconds = sum(e['seconds'] for e in neg)
    n = sum(e['alarms'] for e in neg)
    stats.update(controls=len(neg),seconds=seconds,alarms=n,per_hour=3600*n/seconds,
                 eligible=len(pos),excluded=len(rows)-len(events),paired=len(paired),
                 higher=sum(x>0 for x in paired),recall=stats['timely']/len(pos))
    write_csv(OUT/'events.csv',events)
    write_json(OUT/'fit.json',dict(code=sha256(__file__),index=sha256(OUT/'index.json'),fits=fits,stats=stats))
    print(stats)


if __name__=='__main__':
    run()
