"""Locate failure before or after the history gate. Never fit on these diagnostics."""
import time
import numpy as np
import torch
from src import arrow_trial as tr, paired_tile_gap as gap
from src.foundation_io import write_csv,write_json,sha256


def run():
    torch.set_num_threads(1)
    heads=list(tr.models())
    data=tr.m.load()
    source=tr.m.fc.sources()
    hist=dict(tr.h.s.rec.histories(data))
    rows=[]
    summary=[]
    for i,(nets,levels,excluded,held) in enumerate(heads):
        state=torch.load(tr.a.OUT/f'fold{i}.pt',weights_only=True,map_location='cpu')
        for group,keys in [('train',state['train']),('held',held)]:
            for k in keys:
                if k not in data or data[k][2] is None:
                    continue
                if (k in excluded)!=(group=='train'):
                    raise ValueError('Split')
                x,t,c,_=data[k]
                orig=x,t,torch.tensor([hist[k][v]['novel'] for v in t.tolist()],dtype=torch.bool)
                shift=tr.a.f.load(k,source[k]['digest'])
                for clock,(tile,ts,novel) in zip(tr.a.trial.CLOCKS,(orig,shift)):
                    for mode,model in nets.items():
                        z=tr.a.predict(model,tile)
                        auc=gap.rank(z,ts,c)
                        target=((c-ts)>=1)&((c-ts)<=3)
                        passed=z>levels[mode]
                        rows.append(dict(fold=i,key=k,group=group,clock=clock,mode=mode,rank=auc,
                                         raw=bool((target&passed).any()),accepted=bool((target&passed&novel).any())))
    for mode in ('arrow','posthoc'):
        for group in ('train','held'):
            for clock in tr.a.trial.CLOCKS:
                r=[q for q in rows if (q['mode'],q['group'],q['clock'])==(mode,group,clock)]
                valid=[q['rank'] for q in r if q['rank'] is not None]
                summary.append(dict(mode=mode,group=group,clock=clock,total=len(r),ranked=len(valid),
                                    avg=float(np.mean(valid)),raw=sum(q['raw'] for q in r),
                                    accepted=sum(q['accepted'] for q in r)))
    write_csv(tr.OUT/'audit.csv',rows)
    write_csv(tr.OUT/'diagnosis.csv',summary)
    latencies=[]
    for i,(nets,_,_,held) in enumerate(heads):
        samples=torch.cat([data[k][0] for k in held if k in data])[:110]
        for j,x in enumerate(samples):
            start=time.perf_counter()
            tr.a.predict(nets['arrow'],x[None])
            if j>=10:
                latencies.append(1000*(time.perf_counter()-start))
    timing=dict(n=len(latencies),median_ms=float(np.median(latencies)),p95_ms=float(np.percentile(latencies,95)))
    path=tr.OUT/'latency.json'
    if not path.exists():
        write_json(path,dict(script=sha256(__file__),tile_only=timing))
    print(timing)


if __name__=='__main__':
    run()
