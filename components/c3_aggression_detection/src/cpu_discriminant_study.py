"""Offline statistical learning experiment. Weak labels only."""
import argparse
from pathlib import Path

import torch

from src.cpu_reservoir_study import Reservoir, guard, compare, raw
from src.raw_forest_trial import paired_rank


def describe(x):
    z = torch.log1p(100 * x.double())
    mean = z.mean(2)
    previous = torch.cat([mean[:1], mean[:-1]])
    smoothed = []
    m = mean[0]
    for row in previous:
        m = .8 * m + .2 * row
        smoothed.append(m)
    return torch.cat([mean, z.std(2), mean - torch.stack(smoothed),
                      z[:, :, -2:].mean(2) - z[:, :, :2].mean(2)], 1)


def estimate(features, targets):
    samples, weights = [], []
    for label in (0, 1):
        chunks = [x[targets[key] == label] for key, x in features.items()]
        chunks = [x for x in chunks if len(x)]
        if not chunks:
            raise ValueError('Missing class')
        samples.append(torch.cat(chunks))
        weights.append(torch.cat([x.new_full((len(x),), 1 / (len(x) * len(chunks))) for x in chunks]))
    centers = torch.stack([w @ x for x, w in zip(samples, weights)])
    cov = []
    for x, w, center in zip(samples, weights, centers):
        residual = x - center
        cov.append((residual.T * w) @ residual)
    return centers, torch.stack(cov)


def fit(params, mixing, shrink):
    centers, cov = params
    pooled = cov.mean(0)
    ridge = torch.diag(pooled.diag().clamp_min(1e-5))
    regular = (1 - shrink) * (mixing * cov + (1 - mixing) * pooled) + shrink * ridge
    return centers, torch.linalg.cholesky(regular)


def predict(model, features):
    centers, factors = model
    x = torch.cat(list(features.values()))
    r = (x.unsqueeze(0) - centers[:, None, :]).transpose(1, 2)
    d = torch.linalg.solve_triangular(factors, r, upper=False)
    logp = -.5 * d.square().sum(1) - factors.diagonal(dim1=1, dim2=2).log().sum(1)[:, None]
    margin = logp[1] - logp[0]
    if not torch.isfinite(margin).all():
        raise ValueError('Nonfinite prediction')
    return [p.tolist() for p in (.1 * margin).sigmoid().split([len(x) for x in features.values()])]


def features(data):
    return {k: describe(x) for k, x in data[2].items()}


def audit(nets, data, level):
    scores = raw.predict(nets, data)
    return dict(rank=paired_rank(data, scores), results=raw.evaluate(data, scores, level)[0])


def run(out):
    path = raw.ROOT / 'plan.json'
    plan = raw.read(path)
    guard(plan)
    out.mkdir(parents=True, exist_ok=False)
    train, dev = [raw.load(plan['rows'], role) for role in ('fit', 'dev')]
    params = estimate(features(train), train[3])
    validation = features(dev)
    trials = []
    for mixing in (0., .25, .75):
        for shrink in (.1, .5, .9):
            scores = predict(fit(params, mixing, shrink), validation)
            result, _ = raw.select(dev, scores, max_alarms=1)
            trials.append(dict(mixing=mixing, shrink=shrink, rank=paired_rank(dev, scores), **result))
    best = max(trials, key=lambda r: (r['timely'], r['stable'], -r['false_alarms'],
                                      -r['premature'], r['rank']['mean']))
    model = fit(params, best['mixing'], best['shrink'])
    raw.write_json(out/'development.json', dict(plan=raw.sha256(path), choice=best, trials=trials))
    with (out/'research.pt').open('xb') as f:
        torch.save(dict(model=model, level=best['level'], weak_labels=True), f)
    print('Development', best, flush=True)
    data = raw.load(plan['rows'], 'eval')
    scores = predict(model, features(data))
    stats, events = raw.evaluate(data, scores, best['level'])
    for row in events:
        row['proxy_time_s'] = row.pop('contact_s')
    summary = compare(events)
    summary['discriminant'] = stats
    raw.write_json(out/'comparison.json', dict(summary=summary, records=events,
                   verified_contact=False, archived_references=True, locked_test_used=False))
    print(summary, flush=True)
    old = raw.ROOT/'reservoir_v1'
    if raw.read(old/'development.json')['plan'] != raw.sha256(path):
        raise ValueError('Different reservoir plan')
    cp = torch.load(old/'research.pt', map_location='cpu', weights_only=True)
    nets = []
    for state in cp['states']:
        net = Reservoir(state['mean'].shape[1])
        net.load_state_dict(state)
        nets.append(net.eval())
    diagnosis = {k: audit(nets, d, cp['level']) for k, d in zip(('fit','dev','eval'), (train,dev,data))}
    if diagnosis['eval']['results'] != raw.read(old/'comparison.json')['summary']['reservoir']:
        raise ValueError('Reservoir replay mismatch')
    raw.write_json(out/'reservoir_audit.json', diagnosis)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=raw.ROOT/'discriminant_v1')
    torch.set_num_threads(2)
    run(parser.parse_args().out)
