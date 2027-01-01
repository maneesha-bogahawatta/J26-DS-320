"""Held recording predictions first, then retrospective box audit."""
import csv
from statistics import mean
import torch
from src import participant_fit as f, participant_map as pm, motion_recurrence as rec, paired_tile_gap as gap
from src.foundation_io import sha256, write_csv, write_json

m, read, OUT = f.m, f.read, f.OUT


def check(row, train, dev, held, data):
    k = row['key']
    _, times, contact, _, _ = data[k]
    if k in train or k in dev or contact != row['contact']:
        raise ValueError('Split or label mismatch')
    if contact is not None and (k not in held or (times >= contact).any()):
        raise ValueError('Invalid pre-contact evaluation')


def audit(points, data):
    ann = f.annotations(list(points), data)
    grid = pm.coordinates().tolist()
    table = []
    for k, ticks in ann.items():
        for j, boxes in ticks.items():
            def hit(xy):
                return int(all(f.ref.covers(xy, box) for box in boxes))
            table.append(dict(key=k, tick=j, people=len(boxes),
                              center=hit([10,3]), motion=hit(data[k][3][j].tolist()),
                              **{name:hit(points[k][name][j]) for name in f.MODES},
                              possible=max(map(hit, grid))))
    write_csv(OUT/'coverage.csv', table)
    results = []
    for n in (1,2):
        subset = [r for r in table if r['people']==n]
        keys = sorted({r['key'] for r in subset})
        for name in ('center','motion',*f.MODES,'possible'):
            results.append(dict(people=n, method=name, samples=len(subset), sources=len(keys),
                hits=sum(r[name] for r in subset),
                macro=mean(mean(r[name] for r in subset if r['key']==k) for k in keys)))
    return results


def run():
    torch.set_num_threads(1)
    spec = read(OUT/'plan.json')
    if spec['script'] != sha256(f.__file__) or spec['inference'] != sha256(pm.__file__):
        raise ValueError('Code drift')
    with (OUT/'fits.csv').open() as handle:
        fits = {(int(r['fold']), r['model']):r for r in csv.DictReader(handle)}
    rows = read(rec.OUT/'events.json')
    plan,_,_,_ = m.prior.fit.prepare()
    data = f.inputs()
    points = {}
    for i in range(5):
        train, dev, held = m.prior.fit.d.dt.partitions(plan,i)
        for mode in f.MODES:
            path = OUT/f'{mode}_{i}.pt'
            if sha256(path)!=fits[i,mode]['sha']:
                raise ValueError('Weights drift')
            state = torch.load(path, map_location='cpu', weights_only=True)
            if state['train']!=train or state['dev']!=dev or len(state['models'])!=len(m.SEEDS):
                raise ValueError('Checkpoint mismatch')
            nets = []
            for weights in state['models']:
                net = pm.network()
                net.load_state_dict(weights)
                nets.append(net.eval())
            for r in rows:
                if r['fold']!=i:
                    continue
                check(r,train,dev,held,data)
                k = r['key']
                x,t,c,_,_ = data[k]
                z,loc = pm.predict(nets,x)
                r[mode] = m.prior.alarms(z.tolist(),t.tolist(),state['level'])
                r[mode+'_combined'] = rec.merge(r['contrast'],r[mode])
                if c is not None:
                    points.setdefault(k,{})[mode] = loc.tolist()
                    r[mode+'_rank'] = gap.rank(z,t,c)
    results = rec.evaluate(rows,['contrast','motion_only_guard',*f.MODES,*[n+'_combined' for n in f.MODES]])
    write_json(OUT/'events.json',rows)
    write_json(OUT/'locations.json',points)
    ranks = {}
    for name in f.MODES:
        vals = [r[name+'_rank'] for r in rows if r.get(name+'_rank') is not None]
        ranks[name] = dict(n=len(vals),mean=mean(vals))
    report = dict(events=results, ranks=ranks, coverage=audit(points,data), script=sha256(__file__),
                  upstream=sha256(rec.OUT/'events.json'))
    write_json(OUT/'report.json',report)
    print(report)


if __name__=='__main__':
    run()
