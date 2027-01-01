"""Five-fold, cached CPU development comparison. No new annotation decisions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src import motion_recurrence as rec, pair_rank_trial as pairs, phase5_rank as rank
from src.foundation_io import sha256, write_json

fc = rec.m.fc
d = fc.d
read = d.read
MODES = ('matched', 'uniform', 'static', 'paired')
REFERENCE = Path('outputs/backward_regions_v1/models/events.json')


def load():
    plan = read(d.dt.OUT/'plan.json')
    axes = torch.load(d.dt.OUT/'axes.pt', map_location='cpu', weights_only=True).double()
    if axes.shape != (10, 512) or plan['features'] != sha256(d.dt.ROOT/'hashes.json'):
        raise ValueError('Feature provenance')
    src = fc.sources()
    checks = read(fc.ROOT/'hashes.json')
    main = read(d.dt.ROOT/'frames.json')
    cache, _ = d.dt.sp.load(main, read(d.dt.ROOT/'hashes.json'), axes, [r['key'] for r in main])
    images = {k: item[2] for k,item in cache.items()}
    extra = d.backgrounds()
    if set(images) & set(extra):
        raise ValueError('Extra overlap')
    images.update({k:x for k,(x,t) in extra.items()})
    poses, _ = pairs.streams()
    contacts, bank = {}, {}
    for k,r in src.items():
        t = np.array(r['times'])
        contacts[k] = r.get('label', {}).get('contact_s')
        if contacts[k] is not None and t.max() >= contacts[k]:
            raise ValueError('Post-contact input')
        path = fc.ROOT/(k+'.npz')
        if sha256(path) != checks[k]:
            raise ValueError('Scene metadata drift')
        with np.load(path, allow_pickle=False) as z:
            if (str(z['digest']) != r['digest'] or not np.array_equal(
                    z['idx'], d.extra.sf.frame_numbers(t, float(z['fps'])))):
                raise ValueError('Scene clock drift')
            x, cov, good = rank.features(images[k], t, z['segment'], axes)
        pose = torch.zeros(len(t), 4, dtype=torch.double)
        if k in poses:
            seq = poses[k][:len(t)]
            if len(seq) != len(t) or not np.allclose(t, [v[0] for v in seq], rtol=0, atol=1e-6):
                raise ValueError('Pose clock drift '+k)
            for j,(_, a) in enumerate(seq):
                if len(a):
                    pose[j] = torch.tensor(a[:, [1, 6, 7, 11]].max(0))
        bank[k] = (torch.cat((x, pose), 1), cov, good, t)
    return plan, bank, contacts


def check_split(train, dev, rows, held):
    keys = [r['key'] for r in rows]
    if (len(set(train+dev+keys)) != len(train+dev+keys)
            or set(held) != {r['key'] for r in rows if r['contact'] is not None}):
        raise ValueError('Fold overlap or drift')


def run(out):
    torch.set_num_threads(1)
    plan, bank, contacts = load()
    rows = read(REFERENCE)
    reference = {r['key']:r for r in read(d.OUT/'crossing/results.json')}
    write_json(out/'protocol.json', dict(primary='matched', modes=MODES, threshold='max dev control',
               code=sha256(__file__), rank=sha256(rank.__file__), baseline=sha256(REFERENCE),
               v1=sha256(d.OUT/'crossing/results.json'), axes=sha256(d.dt.OUT/'axes.pt'),
               folds=sha256(d.dt.OUT/'plan.json'), cpu=True, exploratory=True, clock='source'))
    for fold in range(5):
        train, dev, _ = d.dt.partitions(plan, fold)
        held = plan['folds'][fold][2]
        tests = [r for r in rows if r['fold']==fold]
        check_split(train, dev, tests, held)
        for r in tests:
            k = r['key']
            if contacts[k] != r['contact'] or reference[k]['contact'] != r['contact']:
                raise ValueError('Label drift')
            r['V1'] = reference[k]['V1']
        saved = {}
        for mode in MODES:
            model = rank.fit(bank, contacts, train, mode)
            level = max(float(rank.scores(model, bank[k]).max()) for k in dev if contacts[k] is None)
            if not np.isfinite(level):
                raise ValueError('No development controls')
            saved[mode] = dict(level=level, **{k:v.tolist() if torch.is_tensor(v) else v
                                               for k,v in model.items()})
            for r in tests:
                item = bank[r['key']]
                s = rank.scores(model, item)
                r[mode] = rec.merge(item[3][s.numpy()>level].tolist())
        write_json(out/f'fold{fold}.json', dict(train=train, development=dev, models=saved))
        print('Fold', fold, 'matched training events', len(saved['matched']['used']), flush=True)
    table = rec.evaluate(rows, ['motion_only_guard', *MODES])
    # V1 has only one archived pass per recording. Never count it as five independent runs.
    assigned = [r for r in rows if r['assigned']]
    if len(assigned)!=94 or len({r['key'] for r in assigned})!=94:
        raise ValueError('Assignment drift')
    for r in assigned:
        r['seconds'] = reference[r['key']]['seconds']
    comparison = [pairs.first_hits(assigned, m) for m in ['V1','motion_only_guard',*MODES]]
    write_json(out/'results.json', dict(table=table, assigned=comparison, events=rows))
    for row in comparison:
        print(row)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('outputs/phase5_rank_v1'))
    run(parser.parse_args().out)
