"""Training-time placebo. No placebo checkpoint, policy selection or threshold tuning."""
import numpy as np
import torch
from src import ubi_clock_trial as u
from src.foundation_io import write_json,sha256


def draw(rng,r):
    # Uniform 400 ms grid before the original onset. Retain >= 8s context.
    n=int(np.floor((r['original']-3-8)/.4))
    if n<1:
        raise ValueError('Too short')
    return 8+.4*int(rng.integers(n+1))


def run():
    torch.set_num_threads(1)
    root=u.OUT/'placebo'
    seed=417
    size=99
    write_json(root/'plan.json',dict(code=sha256(__file__),seed=seed,n=size,
        measure='mean target vs earlier rank',primary='111',randomization='uniform earlier clock for three changed training recordings',
        trial=sha256(u.OUT/'plan.json'),exploratory=True))
    rng=np.random.default_rng(seed)
    samples,roster=u.load()
    plan,_,bank,labels=u.tr.fit.prepare()
    cache=u.pt.u.features(bank)
    extras=u.pt.extras()
    clocks=[]
    draws=[]
    for _ in range(size):
        choices={}
        group=[]
        for r in roster:
            k=r['key']
            if len(samples[k])==1:
                group.append(samples[k][0])
                continue
            with np.load(u.cc.OUT/(k+'.npz')) as z:
                x=torch.from_numpy(z['x'])
                t=z['ids']/r['fps']
                seg=z['segment']
            for attempt in range(100):
                stamp=draw(rng,r)
                try:
                    example=u.sample(x,t,seg,stamp)
                except ValueError as exc:
                    if str(exc)!='No comparable history':
                        raise
                    continue
                group.append(example)
                choices[k]=stamp
                break
            else:
                raise ValueError('No sample')
        draws.append(group)
        clocks.append(choices)
    draws.extend([[v[index] for v in samples.values()] for index in (0,-1)])
    matrix=[]
    for i in range(5):
        train,dev,held=u.tr.fit.d.dt.partitions(plan,i)
        prior=u.read(u.OUT/f'fold{i}.json')
        if prior['normal_train']!=[k for k in train if labels[k] is None]:
            raise ValueError('Normal fit mismatch')
        rivals=[]
        for k in prior['normal_train']:
            parts=[cache[k]]+extras.get(k,[])
            q=torch.cat([x[v] for x,v in map(u.paths,parts)])
            if len(q):
                rivals.append(q)
        weights=torch.stack([u.fit(group,rivals) for group in draws],1)
        for col,j in ((-2,0),(-1,-1)):
            torch.testing.assert_close(weights[:,col],torch.tensor(prior['weights'][j],dtype=torch.double))
        for k in held:
            if labels[k] is None:
                continue
            z,ok=u.paths(cache[k])
            before,target=u.pt.pw.masks(bank[k][1],labels[k])
            p,q=z[ok&target],z[ok&before]
            if len(p) and len(q):
                diff=(p@weights)[:,None]-(q@weights)[None,:]
                matrix.append(((diff>0).double()+.5*(diff==0)).mean((0,1)).numpy())
    values=np.stack(matrix)
    ranks=values.mean(0)
    reference={r['model']:r for r in u.read(u.OUT/'report.json')['results']}
    if len(values)!=25 or not np.allclose(ranks[-2:],[reference[n]['rank'] for n in ('000','111')]):
        raise ValueError('Endpoint drift')
    delta=values[:,-1]-values[:,-2]
    indices=rng.integers(len(delta),size=(10000,len(delta)))
    stats=dict(original=ranks[-2],reviewed=ranks[-1],placebo_mean=ranks[:-2].mean(),
        at_least=int((ranks[:-2]>=ranks[-1]).sum()),n=size,recordings=len(delta),
        paired_interval=np.quantile(delta[indices].mean(1),[.025,.975]).tolist())
    write_json(root/'results.json',dict(stats=stats,ranks=ranks[:-2].tolist(),clocks=clocks))
    print(stats)


if __name__=='__main__':
    run()
