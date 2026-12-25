"""Track-free posture envelopes. No identity assignment or joint filling."""
import numpy as np
import torch
from src import pair_rank_trial as trial
from src.foundation_io import sha256, write_csv, write_json

pr = trial.pr
read = trial.read
ROOT = trial.ROOT/'posture'


def envelope(rows):
    evidence = []
    for row in pr.dyad.eligible(rows):
        h = row[3]-row[1]
        j = row[5:].reshape(17,3)
        for s in (5,6):
            if j[s,2] < .4:
                continue
            values = []
            for k in (s+2,s+4,s+6):
                dx,dy = (j[k,:2]-j[s,:2])/h
                values += [abs(dx),-dy] if j[k,2]>=.4 else [np.nan,np.nan]
            if min(j[s+2,2],j[s+4,2])>=.4:
                values.append(np.linalg.norm(j[s+2,:2]-j[s+4,:2])/h)
            else:
                values.append(np.nan)
            evidence.append(values)
    if not evidence:
        return None
    x = np.clip(evidence,-1,1)
    valid = np.isfinite(x)
    mask = valid.any(0)
    if not mask[:4].any():
        return None
    high = np.where(mask,np.where(valid,x,-2).max(0),0)
    low = np.where(mask,np.where(valid,x,2).min(0),0)
    return np.r_[high,low,mask]


def sequence(z):
    rows,off = z['observed'],z['offsets']
    old = None
    seq = []
    for t,c,i,j in zip(z['times'],z['segment'],off[:-1],off[1:],strict=True):
        x = envelope(rows[i:j])
        if x is None:
            out = np.empty((0,pr.WIDTH))
        else:
            delta = np.zeros_like(x)
            if old and old[1]==c and 0<t-old[0]<=.65:
                prev = old[2]
                common = x[14:]*prev[14:]
                delta[:14] = (x[:14]-prev[:14])*np.tile(common,2)
                delta[14:] = x[14:]-prev[14:]
            out = np.r_[x,delta][None]
        old = None if x is None else (t,c,x)
        seq.append((float(t),out))
    return seq


def load(keys):
    data = {}
    seen = set()
    banks = [trial.rp.ROOT,trial.rp.det.OUT,trial.dr.OLD.extra.ROOT]
    hashes = {d:read(d/'hashes.json') for d in banks}
    for k in sorted(keys):
        d = next(d for d in banks if k in hashes[d])
        path = d/(k+'.npz')
        if sha256(path)!=hashes[d][k]:
            raise ValueError(k)
        with np.load(path,allow_pickle=False) as z:
            digest = str(z['digest'])
            if digest in seen or str(z['weights'])!=trial.rp.det.SHA:
                raise ValueError('Duplicate source or weight mismatch')
            seen.add(digest)
            data[k] = sequence(z)
    return data


def main():
    torch.set_num_threads(1)
    folds = [read(trial.ROOT/f'fold{i}.json') for i in range(5)]
    events = read(trial.ROOT/'events.json')
    labels = read(trial.rp.rc.ROOT/'plan.json')['rows']
    episodes = {r['key']:[(0.,r['contact'])] for r in events if r['contact'] is not None}
    for r in labels:
        episodes.setdefault(r['key'],[]).extend((z['clear'],z['contact']) for z in r['episodes'])
    keys = {r['key'] for r in events}|set(episodes)
    for f in folds:
        keys.update(f['train']+f['dev'])
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),rank=sha256(pr.__file__),
        parent=sha256(trial.ROOT/'events.json'),delay=.2,threshold='maximum development control',
        exploratory=True,manual=False))
    data = load(keys)
    coverage = []
    for i,f in enumerate(folds):
        train,dev = f['train'],f['dev']
        held = [r for r in events if r['fold']==i]
        if set(train)&set(dev) or set(train+dev)&{r['key'] for r in held}:
            raise ValueError('Leakage')
        pos = {k:pr.grouped(data[k],episodes[k]) for k in train if k in episodes}
        neg = {k:pr.bag(data[k],0,np.inf) for k in train if k not in episodes}
        m = pr.train(pos,neg)
        m['level'] = max(pr.score(m,v) for k in dev if k not in episodes for t,v in data[k] if len(v))
        write_json(ROOT/f'fold{i}.json',dict(**m,train=train,dev=dev))
        for r in held:
            k,c = r['key'],r['contact']
            seq = [(t,x) for t,x in data[k] if c is None or t<c]
            r['posture'] = pr.alarms(seq,m)
            r['union_posture'] = trial.union(r['posture'],r['crowd'])
            if c is not None:
                vals = [pr.score(m,x) for t,x in seq if 1.2<=c-t<=3.2 and len(x)]
                coverage.append(dict(key=k,ticks=len(vals),level=m['level'],peak=max(vals,default=None)))
    table = [trial.first_hits(events,k) for k in ('V1','crowd','ranking','posture','union_posture')]
    write_json(ROOT/'events.json',events)
    write_csv(ROOT/'coverage.csv',coverage)
    write_csv(ROOT/'summary.csv',table)
    print(sum(r['ticks']>0 for r in coverage),sum(r['ticks'] for r in coverage),table)


if __name__=='__main__':
    main()
