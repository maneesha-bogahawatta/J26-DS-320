"""Exploratory CPU order ablation. All permutations use exactly the same past samples."""
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
from src import phase5_trial as trial, phase6_metrics as metrics, phase6_ceiling as ceiling
from src import witness_flow as external
from src.foundation_io import write_json, sha256

read, fc, rank = trial.read, trial.fc, trial.rank
OUT = Path('outputs/movement_order_v1')
ORDERS = {''.join(map(str,p)):p for p in permutations(range(3))}
MODES = [*ORDERS,'bag']
PAIRS = [(0,2),(0,3),(0,4),(0,5),(2,4),(3,4),(3,6),(4,7)]


def describe(tiles):
    """Eight left/right reflection-invariant spatial summaries of each motion field."""
    x,y,m = tiles.double().reshape(-1,3,3,12,12).unbind(2)
    def avg(a):
        return a.mean((-2,-1))
    axis = torch.linspace(-1,1,12,dtype=x.dtype)
    spread = axis.square()+axis[:,None].square()
    return torch.stack([avg(m),m.flatten(2).amax(2),
                        avg(m)-torch.hypot(avg(x),avg(y)),
                        -avg(x*axis),-avg(y*axis[:,None]),
                        avg(m*spread),avg(x.abs()),avg(y.abs())],2)


def representation(a, order):
    # Symmetric features are identical for all orderings, including the bag baseline.
    invariant = torch.cat((a.mean(1),a.amax(1)),1)
    if order is None:
        return torch.cat((invariant,a.new_zeros(len(a),24)),1)
    p,q,r = a[:,order].unbind(1)
    u,v = q-p,r-q
    i,j = zip(*PAIRS)
    area = u[:,i]*v[:,j]-u[:,j]*v[:,i]
    return torch.cat((invariant,r-p,u-v,area),1)


def extract(root, checks, r):
    k = r['key']
    path = root/(k+'.npz')
    if sha256(path)!=checks[k]:
        raise ValueError('Changed cache '+k)
    t = np.asarray(r['times'],float)
    with np.load(path,allow_pickle=False) as z:
        if str(z['digest'])!=r['digest'] or not np.array_equal(
                z['idx'],fc.d.extra.sf.frame_numbers(t,float(z['fps']))):
            raise ValueError('Identity or clock mismatch '+k)
        idx, tiles, _ = trial.rec.m.regions(*(torch.from_numpy(z[f]) for f in ('v','valid','segment')),
                                             torch.from_numpy(t))
    a = torch.zeros(len(t),3,8,dtype=torch.double)
    good = torch.zeros(len(t),dtype=torch.bool)
    a[idx] = describe(tiles)
    good[idx] = True
    return a,a.mean(1)[:,[0,2]],good,t


def transform(item, name):
    return (representation(item[0],ORDERS.get(name)),*item[1:])


def predict(item, heads):
    alarms, scores = {}, {}
    for mode in MODES:
        model,level = heads['bag' if mode=='bag' else '012']
        z = rank.scores(model,transform(item,mode)).numpy()-level
        if not np.isfinite(z[item[2].numpy()]).all():
            raise ValueError('Nonfinite score')
        alarms[mode] = trial.rec.merge(item[3][z>0].tolist())
        scores[mode] = [float(v) if np.isfinite(v) else None for v in z]
    return alarms,scores


def train(i, data, contacts, plan, rows):
    train_ids, dev, _ = fc.d.dt.partitions(plan,i)
    trial.check_split(train_ids,dev,rows,plan['folds'][i][2])
    heads, saved = {}, {}
    for mode in ('012','bag'):
        bank = {k:transform(data[k],mode) for k in train_ids+dev}
        model = rank.fit(bank,contacts,train_ids,'matched')
        level = max(float(rank.scores(model,bank[k]).max()) for k in dev if contacts[k] is None)
        if not np.isfinite(level):
            raise ValueError('Missing controls')
        heads[mode] = model,level
        saved[mode] = dict(level=level,used=model['used'],**{k:model[k].tolist() for k in ('w','mu','std')})
    write_json(OUT/f'fold{i}.json',dict(train=train_ids,dev=dev,heads=saved))
    return heads


def transfer(heads, known):
    checks = read(external.OUT/'hashes.json')
    rows = []
    seen = set(known)
    for r in external.roster():
        if r['digest'] in seen or (r['contact'] is not None and max(r['times'])>=r['contact']):
            raise ValueError('External overlap or late input')
        seen.add(r['digest'])
        alerts,_ = predict(extract(external.OUT,checks,r),heads)
        rows.append(dict(key=r['key'],contact=r['contact'],seconds=r.get('seconds'),alarms=alerts))
    if len(rows)!=24 or sum(r['contact'] is None for r in rows)!=10:
        raise ValueError('Incomplete transfer')
    table = {m:metrics.event(rows,m) for m in MODES}
    write_json(OUT/'transfer.json',dict(rows=rows,table=table))
    for m,e in table.items():
        print('transfer',m,e['timely'],e['early'],e['late'],e['false'],e['rate'])


def run():
    torch.set_num_threads(1)
    plan = read(fc.d.dt.OUT/'plan.json')
    src = fc.sources()
    checks = read(fc.ROOT/'hashes.json')
    ref = metrics.OUT/'scores.json'
    rows = read(ref)['rows']
    if len(rows)!=94 or len({r['key'] for r in rows})!=94:
        raise ValueError('Roster size')
    write_json(OUT/'plan.json',dict(primary='012',ablations=MODES[1:],calibration='strict max dev negative',
        fold_plan=sha256(fc.d.dt.OUT/'plan.json'),reference=sha256(ref),code=sha256(__file__),
        rank=sha256(rank.__file__),flow=sha256(fc.ROOT/'hashes.json'),exploratory=True))
    contacts = {k:r.get('label',{}).get('contact_s') for k,r in src.items()}
    keys = {r['key'] for r in rows}
    for i in range(5):
        train_ids,dev,_ = fc.d.dt.partitions(plan,i)
        keys.update(train_ids+dev)
        if set(train_ids+dev)&{r['key'] for r in rows if r['contact'] is None}:
            raise ValueError('Control contamination')
    data = {}
    for k in sorted(keys):
        if contacts[k] is not None and max(src[k]['times'])>=contacts[k]:
            raise ValueError('Late training frame')
        data[k] = extract(fc.ROOT,checks,src[k])
    print('Checked',len(data),'caches',flush=True)
    frozen = []
    for i in range(5):
        held = [r for r in rows if r['fold']==i]
        heads = train(i,data,contacts,plan,held)
        frozen.append(heads)
        for r in held:
            k = r['key']
            if contacts[k]!=r['contact'] or not np.array_equal(data[k][-1],r['times']):
                raise ValueError('Test timebase')
            alarms,r['scores'] = predict(data[k],heads)
            r['alarms'].update(alarms)
        print('Fitted',i,flush=True)
    table = {}
    for name in MODES:
        e = metrics.event(rows,name)
        table[name] = dict(event=e,ranking=metrics.windows(rows,name),bound=ceiling.audit(rows,name))
        print(name,e['timely'],e['early'],e['late'],e['false'],table[name]['ranking'],flush=True)
    write_json(OUT/'results.json',dict(table=table,rows=rows))
    transfer(frozen[0],{r['digest'] for r in src.values()})


if __name__=='__main__':
    run()
