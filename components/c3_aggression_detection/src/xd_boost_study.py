"""Offline, single external replay after UBI-only training and selection."""
import argparse
from pathlib import Path
import math
import sys
import numpy as np
import torch
from src.cpu_sequence_benchmark import raw, guard
from src.raw_forest_trial import describe
from src.xd_external_inputs import OUT
from src.xd_comparison_audit import verify

sys.path.insert(0, str(Path('outputs/xd_boost_deps').resolve()))
import lightgbm as lgb

SEEDS = (103, 211, 307)


def design(data):
    return np.concatenate([describe(x) for x in data[2].values()])


def training(data):
    y = np.concatenate([a.numpy() for a in data[3].values()])
    if list(data[2]) != list(data[3]):
        raise ValueError('Training keys differ')
    weights = []
    for t in data[3].values():
        labels = t.numpy()
        w = np.zeros(len(t))
        for c in (0, 1):
            n = (labels == c).sum()
            if n:
                w[labels == c] = 1/n
        weights.append(w)
    weights = np.concatenate(weights)
    for c in (0, 1):
        if not (y == c).any():
            raise ValueError('Empty class')
        weights[y == c] *= .5*(y >= 0).sum()/weights[y == c].sum()
    return design(data)[y >= 0], y[y >= 0], weights[y >= 0]


def predict(models, matrix, data):
    scores = np.mean([m.predict(matrix, num_threads=2) for m in models], axis=0)
    lengths = [len(x) for x in data[2].values()]
    if not np.isfinite(scores).all() or sum(lengths) != len(scores):
        raise ValueError('Prediction mismatch')
    return [x.tolist() for x in np.split(scores, np.cumsum(lengths)[:-1])]


def fit(folder):
    plan = raw.read(raw.ROOT/'plan.json')
    guard(plan)
    folder.mkdir(parents=True, exist_ok=False)
    train, dev = [raw.load(plan['rows'],role) for role in ('fit','dev')]
    x,y,w = training(train)
    valid = design(dev)
    trials, ensemble = [], {}
    for leaves in (4, 12, 24):
        models = []
        for seed in SEEDS:
            params = dict(objective='binary', num_leaves=leaves, learning_rate=.04,
                          min_data_in_leaf=32, feature_fraction=.7, bagging_fraction=.8,
                          bagging_freq=1, lambda_l2=8, seed=seed, device_type='cpu',
                          deterministic=True, force_col_wise=True, num_threads=2, verbosity=-1)
            models.append(lgb.train(params,lgb.Dataset(x,label=y,weight=w),num_boost_round=100))
        ensemble[leaves] = models
        choice,_ = raw.select(dev,predict(models,valid,dev),max_alarms=1)
        trials.append(dict(leaves=leaves,**choice))
        print('Development',trials[-1],flush=True)
    best = max(trials,key=lambda s:(s['timely'],s['stable'],-s['false_alarms'],-s['premature']))
    files = {}
    for i,m in enumerate(ensemble[best['leaves']]):
        path = folder/f'model_{i}.txt'
        m.save_model(str(path))
        files[path.name] = raw.sha256(path)
    raw.write_json(folder/'freeze.json',dict(files=files,version=lgb.__version__,seeds=SEEDS,
                   train_sources=len(train[0]),dev_sources=len(dev[0]),trials=trials,choice=best,
                   plan=raw.sha256(raw.ROOT/'plan.json'),roster=raw.sha256(OUT/'external.json'),
                   weak_labels=True,xd_fit=False))


def replay(folder):
    protocol=raw.read(folder/'freeze.json')
    if protocol['roster']!=raw.sha256(OUT/'external.json') or protocol['plan']!=raw.sha256(raw.ROOT/'plan.json'):
        raise ValueError('Changed roster')
    nets=[]
    for filename,digest in protocol['files'].items():
        if raw.sha256(folder/filename)!=digest:
            raise ValueError('Changed model')
        nets.append(lgb.Booster(model_file=str(folder/filename)))
    rows=raw.read(OUT/'external.json')
    if len(rows)!=139 or len(set(r['group'] for r in rows))!=139:
        raise ValueError('Unexpected sources')
    base=raw.ROOT
    try:
        raw.ROOT=OUT
        test=raw.load(rows,'eval')
    finally:
        raw.ROOT=base
    for label in test[1].values():
        label['kind']='xd_segment_proxy'
    stats,records=raw.evaluate(test,predict(nets,design(test),test),protocol['choice']['level'])
    for r in records:
        r['proxy_time_s']=r.pop('contact_s')
    roster={r['key']:r for r in rows}
    check=verify(records,roster)
    for field in ('events','timely','false_alarms','per_hour','control_seconds'):
        if not math.isclose(check[field],stats[field]):
            raise ValueError('Recount mismatch')
    archived=raw.read(OUT/'comparison.json')['models']
    refs={k:verify(v['records'],roster) for k,v in archived.items()}
    result=dict(summary=stats,verification=check,previous=refs,records=records,
                verified_contact=False,previously_examined_cohort=True)
    raw.write_json(folder/'comparison.json',result)
    print(stats,check,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('outputs/xd_boost_20261217'))
    folder=parser.parse_args().out
    torch.set_num_threads(2)
    fit(folder)
    replay(folder)
