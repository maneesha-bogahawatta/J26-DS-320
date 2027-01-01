"""Source-level sensitivity of fixed predictions. No model selection."""
from statistics import mean
import numpy as np
from src import uca_motion_witness as w
from src.foundation_io import write_json, read_csv, sha256


def interval(x):
    return np.quantile(x,[.025,.975]).tolist()


def main():
    events = w.OUT/'events.json'
    category = w.trial.OUT/'category.csv'
    durations = {r['key']:r['seconds'] for r in w.read(w.tr.pc.OUT/'plan.json')['rows']}
    rows = w.read(events)
    names = ['V1','motion_only_guard','grounded','combined','witness_union']
    metrics = w.rec.evaluate(rows,names)
    fights = [r for r in rows if r['contact'] is not None]
    controls = [r for r in rows if r['contact'] is None]
    rng = np.random.default_rng(147)
    ix = rng.integers(26,size=(10000,26))
    jx = rng.integers(68,size=(10000,68))
    hours = np.array(list(durations.values()))/3600
    hits, alarms = {}, {}
    for name,result in zip(names,metrics,strict=True):
        hits[name] = np.array([int(bool(r[name]) and 1<=r['contact']-r[name][0]<=3) for r in fights])
        alarms[name] = np.array([mean(len(r[name]) for r in controls if r['key']==k) for k in durations])
        if hits[name].sum()!=result['timely'] or abs(alarms[name].sum()/hours.sum()-result['mean'])>1e-9:
            raise ValueError('Metric mismatch')
    report = {}
    for name in names:
        delta = hits[name]-hits['motion_only_guard']
        extra = alarms[name]-alarms['motion_only_guard']
        report[name] = dict(recall=interval(hits[name][ix].mean(1)),
            rate=interval(alarms[name][jx].sum(1)/hours[jx].sum(1)),
            paired_recall_change=interval(delta[ix].mean(1)),
            paired_rate_change=interval(extra[jx].sum(1)/hours[jx].sum(1)),
            added=[r['key'] for r,d in zip(fights,delta) if d>0],
            lost=[r['key'] for r,d in zip(fights,delta) if d<0],
            alarm_sources=int((alarms[name]>0).sum()))
    cat = read_csv(category)
    paired = {}
    for kind in ['Fighting','Abuse','Assault','All']:
        sub = [r for r in cat if r['rank'] and kind in ('All',r['category'])]
        refs = [{r['key']:float(r['rank']) for r in sub if r['mode']==mode} for mode in ('transport','grounded')]
        if not refs[0] or refs[0].keys()!=refs[1].keys():
            raise ValueError('Unpaired ranks')
        delta = np.array([refs[1][k]-v for k,v in refs[0].items()])
        paired[kind] = dict(n=len(delta),change=float(delta.mean()),
            interval=interval(rng.choice(delta,size=(10000,len(delta))).mean(1)))
    write_json(w.OUT/'stability.json',dict(code=sha256(__file__),events=sha256(events),category=sha256(category),
               paired=paired,report=report,seconds=float(hours.sum()*3600)))
    print(report,paired)


if __name__=='__main__':
    main()
