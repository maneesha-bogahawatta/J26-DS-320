"""Reproduce Phase 5 alerts exactly before computing continuous-score metrics."""
from pathlib import Path
import numpy as np
import torch
from src import phase5_relative as rel
from src.foundation_io import sha256, write_json

trial, rank, read = rel.trial, rel.rank, rel.trial.read
OUT = Path('outputs/phase6_evaluation_v1')
MODES = ('matched', 'relative')


def model(i, mode):
    orig = read(rel.BASE/f'fold{i}.json')
    obj = orig['models']['matched'] if mode=='matched' else read(rel.OUT/f'fold{i}.json')
    if mode=='relative' and (obj['train']!=orig['train'] or obj['dev']!=orig['development']):
        raise ValueError('Fold provenance mismatch')
    return {k:torch.tensor(obj[k],dtype=torch.double) for k in ('mu','std','w')}, obj['level']


def margins(item, mode, head):
    weights, level = head
    return (rank.scores(weights, rel.relative(item) if mode=='relative' else item)-level).numpy()


def validate():
    p = read(rel.BASE/'protocol.json')
    if (sha256(trial.__file__)!=p['code'] or sha256(rank.__file__)!=p['rank']
        or sha256(trial.d.dt.OUT/'axes.pt')!=p['axes']
        or sha256(rel.__file__)!=read(rel.OUT/'plan.json')['code']):
        raise ValueError('Input drift')


def run():
    torch.set_num_threads(1)
    validate()
    plan, bank, contacts = trial.load()
    saved = read(rel.OUT/'report.json')['rows']
    output = []
    for i in range(5):
        group = [r for r in saved if r['fold']==i]
        state = read(rel.BASE/f'fold{i}.json')
        train,dev,_ = trial.d.dt.partitions(plan,i)
        if train!=state['train'] or dev!=state['development']:
            raise ValueError('Fold change')
        trial.check_split(train,dev,group,plan['folds'][i][2])
        heads = {mode:model(i,mode) for mode in MODES}
        for row in group:
            k = row['key']
            item = bank[k]
            t = item[-1]
            if row['contact']!=contacts[k]:
                raise ValueError(k)
            scores = {}
            for mode in MODES:
                z = margins(item,mode,heads[mode])
                if trial.rec.merge(t[z>0].tolist())!=row[mode] or not np.isfinite(z[item[2]]).all():
                    raise ValueError('Replay mismatch '+k)
                scores[mode] = [float(v) if np.isfinite(v) else None for v in z]
            if row['assigned']:
                output.append(dict(key=k, fold=i, times=t.tolist(), contact=row['contact'],
                    seconds=row['seconds'], scores=scores, alarms={m:row[m] for m in (*MODES,'V1','motion_only_guard')}))
    if len(output)!=94 or len({r['key'] for r in output})!=94:
        raise ValueError('Incomplete replay')
    write_json(OUT/'scores.json',dict(rows=output, replayed=len(saved), script=sha256(__file__),
        hashes={str(f):sha256(f) for root in (rel.BASE,rel.OUT) for f in root.glob('fold*.json')}))
    print('Validated',len(saved),'passes and',len(output),'unique recordings')


if __name__=='__main__':
    run()
