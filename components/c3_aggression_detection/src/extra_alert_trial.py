"""Fit and test per-fold regularised linear filters without changing Motion Guard."""
import json
from pathlib import Path
import numpy as np
from src.foundation_io import write_json, sha256
from src.phase6_metrics import event

ROOT = Path('outputs/extra_alert_filter_v2')
BASE = Path('outputs/movement_order_v1')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def vector(p):
    a,b = np.asarray(p['local']),np.asarray(p['away'])
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all():
        raise ValueError('Invalid region')
    return np.r_[a,a-b]


def fit(data, train, i):
    groups = {g:[] for g in ('target','normal','earlier')}
    for k in train:
        for p in data[k]:
            role = p['roles'].get(str(i))
            if role is not None:
                if role not in groups:
                    raise ValueError('Proposal used during training')
                groups[role].append(vector(p))
    if not all(groups.values()):
        raise ValueError('Missing training class')
    x = np.vstack(list(groups.values()))
    mu = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x-mu)/scale
    y = np.concatenate([np.full(len(v),1. if g=='target' else -1.) for g,v in groups.items()])
    weights = np.concatenate([np.full(len(v),(.5 if g=='target' else .25)/len(v)) for g,v in groups.items()])
    center = weights@z
    z -= center
    w = np.linalg.solve((z.T*weights)@z+np.eye(8),z.T@(weights*y))
    return dict(w=w.tolist(),mu=(mu+center*scale).tolist(),scale=scale.tolist(),
                counts={g:len(v) for g,v in groups.items()})


def decide(p,model):
    x = vector(p)
    margin = float(((x-model['mu'])/model['scale'])@model['w'])
    return dict(t=p['t'],margin=margin,ridge=margin>0,
                spatial=int(((x[:4]>0)&(x[4:]>0)).sum())>=3)


def merge(base, extra):
    result = []
    for tick in sorted(base+extra):
        if not result or tick-result[-1]>=5-1e-9:
            result.append(tick)
    return result


def evaluate(rows,models,data):
    audit = []
    for r in rows:
        i = r['fold']
        alarm = r['alarms']
        items = [decide(p,models[i]) for p in data[r['key']] if p['roles'].get(str(i))=='proposal']
        if [p['t'] for p in items]!=alarm['bag']:
            raise ValueError('Missing or altered proposal')
        for mode in ('ridge','spatial'):
            alarm[mode] = merge(alarm['motion_only_guard'],[p['t'] for p in items if p[mode]])
        alarm['union'] = merge(alarm['motion_only_guard'],alarm['bag'])
        audit.append(dict(key=r['key'],fold=i,proposals=items))
    table = {m:event(rows,m) for m in ('motion_only_guard','union','ridge','spatial')}
    return dict(table=table,audit=audit)


def main():
    from src.extra_alert_filter import mo, w
    data = read(ROOT/'features.json')
    plan = read(ROOT/'plan.json')
    if (plan['axes']!=sha256(w.tiles.gate.OUT/'axes.json') or
        plan['heads']!=[sha256(BASE/f'fold{i}.json') for i in range(5)]):
        raise ValueError('Model drift')
    rows = read(BASE/'results.json')['rows']
    transfer = read(BASE/'transfer.json')['rows']
    guard = {r['key']:r for r in read(mo.external.u.OUT/'guard/report.json')}
    long = {r['key']:r for r in read(mo.external.lc.OUT/'summary.json')['rows']}
    models = []
    for i in range(5):
        split = read(BASE/f'fold{i}.json')
        blocked = set(split['train']+split['dev'])
        if any(r['key'] in blocked for r in rows+transfer if r.get('fold',i)==i):
            raise ValueError('Leakage')
        models.append(fit(data,split['train'],i))
    for r in transfer:
        k = r['key']
        r['fold'] = 0
        if r['contact'] is None:
            if long[k]['seconds']!=r['seconds'] or long[k]['combined']:
                raise ValueError('Long control changed')
        elif guard[k]['first'] is not None or r['contact']!=guard[k]['proxy']:
            raise ValueError('Proxy baseline changed')
        r['alarms']['motion_only_guard'] = []
    result = dict(main=evaluate(rows,models,data),transfer=evaluate(transfer,models,data),
                  code=sha256(__file__),features=sha256(ROOT/'features.json'),models=models)
    if result['main']['table']['union']!=read(BASE/'union.json')['results']['union']:
        raise ValueError('Baseline replay failed')
    write_json(ROOT/'results.json',result)
    for group in ('main','transfer'):
        for m,e in result[group]['table'].items():
            print(group,m,e['timely'],e['early'],e['late'],e['false'],round(e['rate'],3),e['lead_s'])


if __name__=='__main__':
    main()
