"""Offline first-warning study. Compare signed changes to order-blind changes."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src import interval_recount as ir, interval_transfer as it, semantic_pilot as sp
from src.phase_audit import summarize
from src.semantic_union import ROOT, OUT, raw, b, sha256, write_json

DEST = ROOT / 'direction'
MODES = ('signed', 'unsigned')


def changes(x):
    """Odd under local time reversal. A fixed scene offset cancels exactly."""
    result = []
    for half in (1, 3, 5):
        # Subtract the previous block mean from the newest block mean.
        n = 2 * half
        z = torch.zeros_like(x)
        if len(x) >= n:
            pairs = x.unfold(0, n, 1)
            z[n-1:] = (pairs[..., half:] - pairs[..., :half]).mean(-1)
        result.append(z / z.norm(dim=1, keepdim=True).clamp_min(.1))
    return torch.cat(result, dim=1)


def features(sem, video, idx):
    idx = torch.as_tensor(idx,dtype=torch.long)
    if (not len(idx) or len(idx) != len(video) or idx[0] < 0
            or idx[-1] >= len(sem) or torch.any(idx.diff() <= 0)):
        raise ValueError('Unsupported feature alignment')
    a = changes(F.normalize(sem))
    embed = F.normalize(video[:, :-1].chunk(2, dim=1)[0])
    v = video.new_zeros(len(sem), 3*embed.size(1))
    breaks = [0] + (torch.where(idx.diff() > 1)[0]+1).tolist() + [len(idx)]
    for left,right in zip(breaks,breaks[1:]):
        v[idx[left:right]] = changes(embed[left:right])
    return torch.cat((a, v), dim=1)


def prepare():
    roster, splits = b.split_plan()
    plan = raw.read(OUT/'plan.json')
    rows = raw.read(ROOT/'frames.json')
    video = b.inputs(roster)
    fit, dev = it.add_normal(video)
    extra = ir.extra()
    if (plan['folds'] != splits or sorted(fit) != plan['fit_extra']
            or sorted(dev) != plan['dev_extra'] or plan['extra'] != sorted(extra, key=b.P.order)
            or plan['controls'] != b.assign(splits[0][3])
            or plan['features'] != sha256(ROOT/'hashes.json') or len(set(r['digest'] for r in rows)) != 85):
        raise ValueError('Reference drift')
    video.update(extra)
    axes = torch.load(OUT/'axes.pt', map_location='cpu', weights_only=True)
    cache, semantic = sp.load(rows, raw.read(ROOT/'hashes.json'), axes, list(video))
    bank = {}
    for k, (c, idx, x, label) in video.items():
        a, _, s, l = cache[k]
        if (l != label or a['start'] != c['start'] or a['end'] != c['end']
                or any(t['segment_id'] != c['records'][0]['segment_id'] or t['t_s'] != z['t_s']
                       for t, z in zip(c['records'], a['records'], strict=True))):
            raise ValueError('Discontinuous or mismatched input ' + k)
        bank[k] = features(s, x, idx)
    return roster, plan, video, cache, semantic, bank


def partitions(plan, i):
    fit, dev, held, _ = plan['folds'][i]
    train = fit + plan['fit_extra']
    validation = dev + plan['dev_extra']
    test = held + plan['controls'][i] + plan['extra'][i::5]
    ids = train + validation + test
    if len(set(ids)) != len(ids):
        raise ValueError('Source overlap')
    return train, validation, test


def fit_head(cache, bank, train):
    """Ranking loss vs same-recording earlier frames plus hard control negatives."""
    parts, events, controls = [], [], []
    for k in train:
        c, _, _, l = cache[k]
        t = l['contact_s']
        x = bank[k]
        parts.append(x)
        if t is None:
            controls.append(len(parts)-1)
        else:
            lead = x.new_tensor([t-r['t_s'] for r in c['records']])
            # A second above-threshold sample is needed for the existing replay policy.
            pos = (lead >= 1.4) & (lead <= 3.)
            pre = lead > 3.
            if not pos.any() or not pre.any():
                raise ValueError('No timing contrast ' + k)
            events.append((len(parts)-1, pos, pre))
    X = torch.cat(parts)
    lengths = list(map(len, parts))
    w = X.new_zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=50, line_search_fn='strong_wolfe')

    def hard(z):
        return .25 * (torch.logsumexp(z * 4, 0) - z.new_tensor(len(z)).log())

    def closure():
        opt.zero_grad()
        logits = (X @ w).split(lengths)
        target = torch.stack([logits[i][p].mean() for i,p,_ in events])
        earlier = torch.stack([hard(logits[i][e]) for i,_,e in events])
        normal = torch.stack([hard(logits[i]) for i in controls])
        loss = (F.softplus(1 + earlier - target).mean()
                + F.softplus(1 + normal[:, None] - target).mean() + .02 * w.square().sum())
        loss.backward()
        return loss

    opt.step(closure)
    return dict(train=train, beta=w.detach(), centre=torch.zeros_like(w), bias=0.)


def audit(rows, plan, roster):
    main = [r for r in rows if r['source'] in roster]
    if len(rows) != 53 or len({r['source'] for r in rows}) != 53:
        raise ValueError('Expected 53 unique sources')
    for i in range(5):
        rr = [r for r in rows if r['fold'] == i]
        ids = partitions(plan, i)[2]
        if sorted(r['source'] for r in rr) != sorted(ids):
            raise ValueError('Unpaired evaluation')
        b.validate([r for r in rr if r['source'] in roster], roster, [k for k in ids if k in roster])
    for k,v in b.recount(main, plan['folds'], roster).items():
        if abs(b.aggregate(main)[k] - v) > 1e-6:
            raise ValueError('Main recount mismatch')
    summary = b.aggregate(rows)
    if abs(summary['control_seconds'] - 2697.053333333333) > 1e-5:
        raise ValueError('Exposure changed')
    prefix_s = sum(r['contact_s'] - 3 for r in rows if r['contact_s'] is not None)
    early = sum(t < r['contact_s'] - 3 for r in rows if r['contact_s'] is not None for t in r['warnings'])
    return dict(**summary, prefix_seconds=prefix_s, pre_window_alarms=early,
                pre_window_per_hour=early * 3600 / prefix_s, phase=summarize(rows))


def run(out):
    roster, plan, video, cache, _, signed = prepare()
    banks = dict(signed=signed, unsigned={k:x.abs() for k,x in signed.items()})
    out.mkdir(exist_ok=False, parents=True)
    write_json(out/'protocol.json', dict(plan=plan, modes=MODES, script=sha256(Path(__file__)),
               exploratory=True, new_manual_labels=False, no_static_gate=True))
    for i in range(5):
        train, dev, _ = partitions(plan, i)
        for mode, bank in banks.items():
            m = fit_head(cache, bank, train)
            m['level'], m['dev'] = sp.calibrate(*it.score(cache, bank, dev, m))
            print(i, mode, m['dev']['timely'], m['dev']['premature'], m['level'], flush=True)
            torch.save(m, out/f'{mode}{i}.pt')
    reports = {k:[] for k in ('V1', *MODES)}
    for i in range(5):
        train, _, ids = partitions(plan, i)
        baseline = ir.v1(video, ids, i)
        reports['V1'].extend(dict(r,fold=i) for r in baseline)
        for mode, bank in banks.items():
            m = torch.load(out/f'{mode}{i}.pt', weights_only=True, map_location='cpu')
            if m['train'] != train:
                raise ValueError('Wrong reference')
            _, rr = raw.evaluate(*it.score(cache, bank, ids, m), m['level'])
            reports[mode].extend(dict(r,fold=i) for r in rr)
    stats = {k:audit(rr,plan,roster) for k,rr in reports.items()}
    write_json(out/'comparison.json',dict(summary=stats,records=reports))
    for k,s in stats.items():
        print(k, s['timely'], s['premature'], s['late'], s['silent'], s['false_alarms'], s['pre_window_alarms'])


if __name__ == '__main__':
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEST)
    run(parser.parse_args().out)
