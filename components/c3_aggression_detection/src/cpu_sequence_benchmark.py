"""Offline weak-label benchmark, no deployment integration."""
import argparse
from pathlib import Path
import torch
from torch import nn
from src import raw_trial_cpu as raw


class SequenceClassifier(nn.Module):
    def __init__(self, width, family):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, width, 1))
        self.register_buffer("scale", torch.ones(1, width, 1))
        self.family = family
        self.embed = nn.Sequential(nn.Linear(width, 24), nn.LayerNorm(24), nn.SiLU())
        if family == "gru":
            self.encoder = nn.GRU(24, 24, batch_first=True)
        elif family == "attention":
            self.pos = nn.Parameter(torch.randn(1, 6, 24)*.05)
            self.encoder = nn.TransformerEncoderLayer(24, 3, 48, .25, batch_first=True)
        elif family != "pool":
            raise ValueError(family)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(48, 1))

    def forward(self, x):
        z = self.embed(torch.asinh((x-self.mean)/self.scale).transpose(1,2))
        if self.family == "gru":
            z = self.encoder(z)[0]
        elif self.family == "attention":
            z = self.encoder(z + self.pos)
        return self.head(torch.cat([z.mean(1), z.amax(1)], 1)).flatten()


def guard(plan):
    if raw.sha256(raw.LOCK)!=plan['locked'] or raw.sha256(raw.REFERENCE)!=plan['reference']:
        raise ValueError("Manifest changed")
    seen = {}
    for row in plan['rows']:
        if row['role'] not in ('fit','dev','eval'):
            raise ValueError("Unexpected split")
        for field in ('key','group','digest'):
            if seen.setdefault((field,row[field]),row['role']) != row['role']:
                raise ValueError("Overlap across splits")


def compare(events):
    def roster(rows):
        return sorted((r['source'],r['start_s'],r['end_s'],r['proxy_time_s']) for r in rows)
    archive = raw.read(raw.REFERENCE)
    summary = {}
    for key in ('V1','crossfit'):
        old = archive[key]['UBI']
        if roster(old['records']) != roster(events):
            raise ValueError("Unmatched evaluation")
        stats = raw.summarize([dict(r,contact_s=r['proxy_time_s']) for r in old['records']])
        if any(stats[k]!=old['stats'][k] for k in ('events','timely','control_seconds','false_alarms')):
            raise ValueError("Archive mismatch")
        summary[key] = stats
    return summary


def run(out):
    plan = raw.read(raw.ROOT/'plan.json')
    guard(plan)
    out.mkdir(parents=True, exist_ok=False)
    train, dev = [raw.load(plan['rows'], role) for role in ('fit','dev')]
    seeds = [103,211,307]
    candidates = {}
    models = {}
    for family in ('gru','attention','pool'):
        nets = []
        for seed in seeds:
            net, sizes = raw.fit(train, seed, factory=lambda w: SequenceClassifier(w, family))
            nets.append(net)
        models[family] = nets
        choice, _ = raw.select(dev,raw.predict(nets,dev),max_alarms=1)
        candidates[family] = choice
        print(family,choice,flush=True)
    def rank(name):
        r = candidates[name]
        return r['timely'],r['stable'],-r['false_alarms'],-r['premature']
    name = max(candidates,key=rank)
    raw.write_json(out/'development.json',dict(selected=name,development=candidates,
                   seeds=seeds,counts=sizes,plan=raw.sha256(raw.ROOT/'plan.json')))
    with (out/'research.pt').open('xb') as f:
        torch.save(dict(states=[m.state_dict() for m in models[name]],family=name,
                        weak_labels=True,level=candidates[name]['level']),f)
    data = raw.load(plan['rows'],'eval')
    stats, events = raw.evaluate(data,raw.predict(models[name],data),candidates[name]['level'])
    for r in events:
        r['proxy_time_s'] = r.pop('contact_s')
    summary = compare(events)
    summary[name] = stats
    raw.write_json(out/'comparison.json',dict(summary=summary,records=events,
                   archived_references=True,verified_contact=False,locked_test_used=False))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=raw.ROOT/'sequence_v1')
    torch.set_num_threads(2)
    run(parser.parse_args().out)
