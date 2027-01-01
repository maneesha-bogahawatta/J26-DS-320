"""Post-hoc within-scene ablation and frozen-score timing diagnostics."""
from pathlib import Path
import numpy as np
import torch
from src import phase5_trial as trial
from src.foundation_io import write_json, sha256

OUT = Path('outputs/phase5_relative_v1')
BASE = Path('outputs/phase5_rank_v1')
rank = trial.rank


def relative(item):
    x, cov, valid, t = item
    y = x.clone()
    history = []
    for i, row in enumerate(x):
        if not valid[i]:
            history.clear()
            continue
        y[i, :10] = row[:10]-torch.stack(history[-10:]).mean(0) if history else 0.
        history.append(row[:10])
    return y, cov, valid, t


def diagnostic(item, scores, c):
    t = item[-1]
    lead = c-t
    earlier = (lead>3) & np.isfinite(scores)
    target = (lead>=1) & (lead<=3) & np.isfinite(scores)
    if not target.any() or not earlier.any():
        return None
    a, b = scores[target], scores[earlier]
    diff = a[:,None]-b[None,:]
    return dict(win=float((diff>0).mean()+.5*(diff==0).mean()),
                gap=float(a.max()-b.max()), peak=float(a.max()))


def run():
    torch.set_num_threads(1)
    protocol = trial.read(BASE/'protocol.json')
    if protocol['rank'] != sha256(rank.__file__) or protocol['code'] != sha256(trial.__file__):
        raise ValueError('Code drift')
    write_json(OUT/'plan.json', dict(code=sha256(__file__), base=sha256(BASE/'results.json'),
               method='relative last ten usable ticks', level='maximum development negative',
               diagnostic='within-source pairwise win and peak gap', exploratory=True))
    plan, bank, contacts = trial.load()
    centered = {k:relative(v) for k,v in bank.items()}
    rows = trial.read(BASE/'results.json')['events']
    checks = []
    for fold in range(5):
        train, dev, _ = trial.d.dt.partitions(plan, fold)
        tests = [r for r in rows if r['fold']==fold]
        trial.check_split(train, dev, tests, plan['folds'][fold][2])
        original = trial.read(BASE/f'fold{fold}.json')['models']['matched']
        old = {k:torch.tensor(original[k], dtype=torch.double) for k in ('mu','std','w')}
        model = rank.fit(centered, contacts, train, 'matched')
        threshold = max(float(rank.scores(model, centered[k]).max()) for k in dev if contacts[k] is None)
        if not np.isfinite(threshold):
            raise ValueError('No control level')
        write_json(OUT/f'fold{fold}.json', dict(train=train, dev=dev, level=threshold, used=model['used'],
                   **{k:model[k].tolist() for k in old}))
        for r in tests:
            k = r['key']
            for name, data, fitted, level in [('matched',bank,old,original['level']),
                                               ('relative',centered,model,threshold)]:
                item = data[k]
                z = rank.scores(fitted, item).numpy()
                alerts = trial.rec.merge(item[-1][z>level].tolist())
                if name=='matched' and alerts != r[name]:
                    raise ValueError('Replay drift')
                r[name] = alerts
                if r['contact'] is not None:
                    checks.append(dict(key=k, model=name, level=level,
                                      summary=diagnostic(item,z,r['contact'])))
    table = trial.rec.evaluate(rows, ['matched','relative','motion_only_guard'])
    assigned = [trial.pairs.first_hits([r for r in rows if r['assigned']],m)
                for m in ['matched','relative','motion_only_guard']]
    write_json(OUT/'report.json', dict(diagnostic=checks, table=table, assigned=assigned, rows=rows))
    print(table, assigned)
    for name in ['matched','relative']:
        values = [r['summary'] for r in checks if r['model']==name and r['summary']]
        print(name, len(values), np.mean([r['win'] for r in values]), sum(r['gap']>0 for r in values))


if __name__ == '__main__':
    run()
