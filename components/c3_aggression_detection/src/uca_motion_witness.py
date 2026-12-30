"""Require a causal local motion witness for a caption model rescue."""
import math
import torch
from src import uca_transfer_trial as trial
from src.foundation_io import sha256, write_json

tr, rec, read = trial.tr, trial.rec, trial.read
m = rec.m
OUT = trial.OUT / 'witness'


def calibrate(pairs):
    # One semantic maximum per normal recording. First maximum breaks ties.
    peaks = []
    for semantic, motion in pairs:
        if len(semantic) != len(motion):
            raise ValueError('Unaligned scores')
        valid = torch.isfinite(semantic) & torch.isfinite(motion)
        if valid.any():
            peaks.append(float(motion[valid][semantic[valid].argmax()]))
    if not peaks:
        raise ValueError('Empty calibration')
    return sorted(peaks)[math.ceil(.95 * len(peaks))-1], len(peaks)


def gate(times, semantic, motion, cutoff, witness):
    if not all(map(math.isfinite, (cutoff, witness))) or len(times)!=len(semantic) or len(times)!=len(motion):
        raise ValueError('Invalid gate inputs')
    ok = torch.isfinite(semantic) & torch.isfinite(motion) & (motion>witness)
    return tr.alarms(torch.where(ok,semantic,-torch.inf).tolist(), times, cutoff)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    source = trial.OUT
    protocol = dict(code=sha256(__file__), calibration='95th percentile of local motion at semantic maxima on dev normals',
                    model='grounded', primary='witness_union', exploratory=True,
                    files={k:sha256(source/(k+'.json')) for k in ('events','grounded','report')},
                    checkpoints=[sha256(m.OUT/f'fold{i}.pt') for i in range(5)])
    write_json(OUT/'plan.json',protocol)
    plan,_,bank,labels = tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache = trial.features(bank)
    data = m.load()
    w = torch.tensor(read(source/'grounded.json')['weights'],dtype=torch.double)
    levels = read(source/'report.json')['thresholds']
    rows = read(source/'events.json')
    calibration = []
    for i in range(5):
        train,dev,held = tr.fit.d.dt.partitions(plan,i)
        saved = torch.load(m.OUT/f'fold{i}.pt',weights_only=True,map_location='cpu')
        if train!=saved['train'] or dev!=saved['dev'] or set(train+dev)&set(held):
            raise ValueError('Split drift')
        nets = []
        for weights in saved['models']:
            net = m.network()
            net.load_state_dict(weights)
            nets.append(net.eval())

        def aligned(k):
            x,t,_,_ = data[k]
            lookup = dict(zip(t.tolist(),m.predict(nets,x).tolist(),strict=True))
            clock = bank[k][1]
            if set(lookup).difference(clock):
                raise ValueError('Motion clock drift')
            return tr.scores(cache[k],w), torch.tensor([lookup.get(s,float('nan')) for s in clock])

        controls = [k for k in dev if labels[k] is None]
        witness,n = calibrate(aligned(k) for k in controls)
        calibration.append(dict(fold=i,n=n,level=witness,controls=controls))
        cutoff = levels[i]['grounded']
        for row in rows:
            if row['fold']!=i:
                continue
            k = row['key']
            if k in train+dev or (row['contact'] is not None and k not in held):
                raise ValueError('Evaluation overlap')
            times = bank[k][1]
            sem, motion = aligned(k)
            if tr.alarms(sem.tolist(),times,cutoff)!=row['grounded']:
                raise ValueError('Caption replay mismatch')
            row['witness'] = gate(times,sem,motion,cutoff,witness)
            row['witness_union'] = rec.merge(row['motion_only_guard'],row['witness'])
    results = rec.evaluate(rows,['V1','motion_only_guard','combined','witness','witness_union'])
    write_json(OUT/'events.json',rows)
    write_json(OUT/'report.json',dict(results=results,calibration=calibration))
    print([(a['n'],a['level']) for a in calibration],results)


if __name__=='__main__':
    main()
