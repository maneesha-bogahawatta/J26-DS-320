"""Causal, source-balanced CLIP ranking. Event times enter training only."""
import numpy as np
import torch
from torch.nn import functional as F


def features(x, times, segments, axes):
    """Return past-only features, motion matching covariates and a usable flag."""
    t = np.asarray(times, dtype=float)
    if (not len(t) or len(t) != len(x) or len(segments) != len(t)
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not torch.isfinite(x).all()):
        raise ValueError("Bad RGB input")
    reset = np.r_[True, (np.diff(t) > .65) | (np.diff(segments) != 0)]
    ids = np.arange(len(t))
    start = np.maximum.accumulate(np.where(reset, ids, 0))
    x = F.normalize(x.double(), dim=1)
    z = x @ axes.double().T
    speed = (x-x[np.maximum(ids-1, start)]).norm(dim=1)
    def mean(a, left, right):
        sums = torch.cat((a.new_zeros(1, a.shape[1]), a.cumsum(0)))
        return (sums[right]-sums[left])/torch.tensor(right-left)[:, None]
    # Two recent observations versus two preceding observations.
    mid = np.maximum(ids-1, start)
    old = np.maximum(ids-3, start)
    recent = mean(z, mid, ids+1)
    past = mean(z, old, np.maximum(old+1, mid))
    previous = z[np.maximum(ids-1, start)]
    motion = mean(speed[:, None], np.maximum(start, ids-2), ids+1)
    displacement = (x-x[np.maximum(start, ids-3)]).norm(dim=1, keepdim=True)
    cov = torch.cat((motion, displacement), 1)
    dynamic = torch.cat((recent-past, z-previous, (recent-past).abs()), 1)
    return torch.cat((recent, dynamic), 1), cov, torch.tensor(ids-start >= 3)


def matches(t, good, cov, contact, matched):
    # Demand disjoint recent four-sample blocks. Earlier periods need not be benign.
    lead = contact - torch.as_tensor(t, dtype=torch.double)
    pairs = []
    for j in torch.where(good & (lead >= 1) & (lead <= 3))[0].tolist():
        old = torch.where(good & (lead > 3) & (torch.arange(len(t)) <= j-4))[0]
        if not len(old):
            continue
        if matched:
            dist = (cov[old]-cov[j]).square().sum(1)
            old = old[dist.argsort(stable=True)[:3]]
        pairs.append((j, old))
    return pairs


def fit(bank, contacts, keys, mode):
    if mode not in ('matched', 'uniform', 'static', 'paired'):
        raise ValueError(mode)
    normal = [bank[k][0][bank[k][2]] for k in keys if contacts[k] is None]
    normal = [x for x in normal if len(x)]
    if not normal:
        raise ValueError('No usable training negatives')
    mu = torch.stack([x.mean(0) for x in normal]).mean(0)
    std = torch.stack([(x-mu).square().mean(0) for x in normal]).mean(0).sqrt().clamp_min(1e-5)
    width = {'static':10, 'paired':len(mu)}.get(mode, 40)
    def norm(x):
        return ((x-mu)/std).clamp(-4, 4)[:, :width]
    controls = [norm(x) for x in normal]
    differences, targets, used = [], [], []
    for k in keys:
        if contacts[k] is None:
            continue
        x, cov, good, t = bank[k]
        pairs = matches(t, good, cov, contacts[k], mode != 'uniform')
        if not pairs:
            continue
        z = norm(x)
        # Each recording contributes one average contrast and one target.
        differences.append(torch.stack([z[j]-z[old].mean(0) for j, old in pairs]).mean(0))
        targets.append(torch.stack([z[j] for j, _ in pairs]).mean(0))
        used.append(k)
    if len(used) < 2:
        raise ValueError('Insufficient eligible training recordings')
    delta, pos = torch.stack(differences), torch.stack(targets)
    w = torch.zeros(width, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        # Smooth maximum per normal source. Equal recording weights.
        peaks = torch.stack([torch.logsumexp(x@w, 0)-np.log(len(x)) for x in controls])
        loss = (F.softplus(-(delta@w)).mean()
                + .5*F.softplus(peaks[:, None]-(pos@w)[None, :]).mean()
                + .15*w.square().sum())
        loss.backward()
        return loss
    opt.step(closure)
    if not torch.isfinite(w).all():
        raise ValueError('Invalid weights')
    return dict(mu=mu[:width], std=std[:width], w=w.detach(), used=used)


def scores(model, item):
    x, _, good, _ = item
    z = ((x[:, :len(model['w'])]-model['mu'])/model['std']).clamp(-4, 4)
    return (z@model['w']).masked_fill(~good, -torch.inf)
