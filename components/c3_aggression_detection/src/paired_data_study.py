"""Offline distribution study. No individual predictions or persisted fitted model."""
import json
import numpy as np
from src import raw_trial_cpu as raw


def pair(times, anchor):
    t = np.asarray(times, float)
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid sample clock")
    idx = [int(np.argmin(abs(t - anchor + d))) for d in (4.4, 2.)]
    if np.max(abs(t[idx] - anchor + [4.4, 2.])) > .201:
        return None
    return idx


def collect(rows, role, placebo=False):
    contexts, _, values, _ = raw.load(rows, role)
    groups = {}
    omitted = 0
    by_key = {r['key']: r for r in rows}
    for c in contexts:
        key = c['video_id']
        row = by_key[key]
        case = row['onset'] is not None
        anchor = row['onset'] if case else (row['start'] + row['end']) / 2 + 2
        times = [r['t_s'] for r in c['records']]
        indices = pair(times, anchor)
        if placebo:
            prior = pair(times, anchor-2.4)
            indices = prior[:1]+indices if prior and indices and prior[1]==indices[0] else None
        if indices is None:
            omitted += 1
            continue
        label, samples = groups.setdefault(row['group'], (case, []))
        if label != case:
            raise ValueError("Mixed group")
        samples.append(values[key][indices].numpy().mean(axis=2, dtype=float))
    x = np.stack([np.mean(s, axis=0) for _, s in groups.values()])
    y = np.array([label for label, _ in groups.values()])
    return x, y, dict(rows=len(contexts), omitted=omitted, cases=int(y.sum()),
                      controls=int((~y).sum()))


def kernel(ref, x):
    scale = np.maximum(ref.std(0), 1e-9)
    def squared(v):
        z = (v - ref.mean(0)) / scale
        norm = (z*z).sum(1)
        return np.maximum(norm[:, None] + norm - 2*z@z.T, 0)
    d = squared(ref)
    width = np.median(d[np.triu_indices(len(d), 1)])
    if width <= 0:
        raise ValueError("Degenerate reference")
    return np.exp(-squared(x)/(2*width))


def study(k, y, draws=9999, family=3):
    if min(y.sum(), (~y).sum()) < 2:
        raise ValueError("Insufficient groups")
    rng = np.random.default_rng(2718)
    w = np.where(y, 1/y.sum(), -1/(~y).sum())
    weights = np.stack([w] + [rng.permutation(w) for _ in range(draws)])
    stats = ((weights @ k)*weights).sum(1)
    p = float((1 + (stats[1:] >= stats[0]-1e-12).sum())/(1+draws))
    return dict(mmd2=float(stats[0]), null_median=float(np.median(stats[1:])),
                p=p, adjusted_p=min(1., family*p))


def run():
    plan = raw.read(raw.ROOT/'plan.json')
    if raw.sha256(raw.LOCK) != plan['locked']:
        raise ValueError("Split changed")
    rows = [r for r in plan['rows'] if r['role'] in ('fit', 'dev')]
    a, b = [{r['group'] for r in rows if r['role']==role} for role in ('fit','dev')]
    if a & b:
        raise ValueError("Source overlap")
    ref, _, fit = collect(rows, 'fit')
    dev, y, counts = collect(rows, 'dev')
    out = dict(fit=fit, development=counts, permutations=9999, labels="weak UBI only")
    for name, transform in [('change', lambda v: v[:,1]-v[:,0]),
                            ('earlier', lambda v: v[:,0]), ('later', lambda v: v[:,1])]:
        out[name] = study(kernel(transform(ref), transform(dev)), y)
    triple, labels, out['follow_up_groups'] = collect(rows, 'dev', True)
    baseline = ref[:,1]-ref[:,0]
    early, late = np.diff(triple, axis=1).transpose(1,0,2)
    joint = kernel(baseline, np.concatenate([early, late]))
    n = len(labels)
    contrast = joint[:n,:n]+joint[n:,n:]-joint[:n,n:]-joint[n:,:n]
    for name, k in [('placebo', joint[:n,:n]), ('same_subset', joint[n:,n:]),
                    ('paired_contrast', contrast)]:
        out[name] = study(k, labels)
    return out


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
