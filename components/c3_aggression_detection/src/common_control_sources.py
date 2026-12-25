"""Trace upstream trigger provenance without treating negative exposures as training data."""
from src import common_controls as study
from src.foundation_io import write_csv,write_json,sha256

read=study.read
OUT=study.OUT


def trigger(t,times,actors,watches):
    i=times.index(t)
    # Crowd confirmation can delay the original signal by a single sample.
    nearby=times[max(0,i-1):i+1]
    actor=any(x in actors for x in nearby)
    watch=any(x in watches for x in nearby)
    if not actor and not watch:
        raise ValueError('No proposal origin')
    return 'both' if actor and watch else 'actor' if actor else 'watch'


def run():
    study.torch.set_num_threads(1)
    models=[study.pc.states(i) for i in range(5)]
    plan=read(study.pc.OUT/'plan.json')
    if plan['models']!=[m[2] for m in models]:
        raise ValueError('Models changed')
    d=study.pc.fc.d
    _,_,_,cache,_,_=d.dt.prepare()
    bank=d.backgrounds()
    for k,(c,_,x,_) in cache.items():
        bank[k]=(x,[v['t_s'] for v in c['records']])
    origins=[]
    for r in plan['rows']:
        k=r['key']
        record=read(OUT/(k+'.json'))
        for fold,events in enumerate(record['base']):
            if not events:
                continue
            a,f,_=models[fold]
            monitor=study.cp.bm.Monitor(f,a)
            x,times=bank[k]
            with study.np.load(study.pc.fc.ROOT/(k+'.npz')) as z:
                scenes=z['segment']
            seq=[monitor.step(t,v,int(s)) for t,v,s in zip(times,x,scenes,strict=True)]
            actors=[t for t,v in zip(times,seq) if v['actor_warning']]
            watches=[t for t,v in zip(times,seq) if v['alarm']]
            for t in events:
                origins.append(dict(key=k,fold=fold,assigned=fold==r['fold'],proposal=t,
                    path=trigger(t,times,actors,watches),accepted=any(t<=u<=t+5 for u in record['alerts'][fold])))
    write_csv(OUT/'origins.csv',origins)
    write_json(OUT/'origin_receipt.json',dict(code=sha256(__file__),summary=sha256(OUT/'summary.csv')))
    print((OUT/'origins.csv').read_text())


if __name__=='__main__':
    run()
