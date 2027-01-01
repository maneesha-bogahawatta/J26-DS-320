"""Compare serialized traces and wall lag distributions without changing any decision."""
import numpy as np
from src import single_pass_delivery as study
from src.foundation_io import sha256,write_csv,write_json


def stats(values):
    v=np.array(values)
    if not np.isfinite(v).all() or v.min()<0:
        raise ValueError('Invalid wall lag')
    return dict(ticks=len(v),median=float(np.median(v)),p95=float(np.quantile(v,.95)),
                p99=float(np.quantile(v,.99)),worst=float(v.max()),over_400ms=int((v>.4).sum()))


def run():
    d=study.d
    plan=d.read(study.OUT/'plan.json')
    if plan['player']!=sha256(study.single.__file__) or plan['code']!=sha256(study.__file__):
        raise ValueError('Study changed')
    values={'original':[],'single':[]}
    rows=[]
    for item in plan['schedule']:
        k=item['key']
        row=dict(key=k,fold=item['fold'])
        traces=[]
        for name,root in zip(values,[d.OUT,study.OUT]):
            folder=root/k
            receipt=d.read(folder/'receipt.json')
            if receipt['video']!=item['digest'] or receipt['trace']!=sha256(folder/'trace.csv'):
                raise ValueError('Trace mismatch')
            trace=study.trace(folder)
            traces.append(trace)
            delays=[float(q['elapsed'])-float(q['t']) for q in trace]
            values[name].extend(delays)
            row[name+'_p95']=stats(delays)['p95']
            last=trace[-1]
            wall=float(last['elapsed']) if last['branch'] else None
            row[name+'_lead']=None if wall is None else item['contact']-wall
            row[name+'_status']=d.prior.classify(item['contact'],wall)
        row['identical']=study.compare(*traces)['exact']
        rows.append(row)
    if len(rows)!=26:
        raise ValueError('Missing recording')
    summary={name:stats(v) for name,v in values.items()}
    summary.update(lower_p95=sum(r['single_p95']<r['original_p95'] for r in rows),
                   identical=sum(r['identical'] for r in rows))
    write_json(study.OUT/'timing.json',summary)
    write_csv(study.OUT/'timing.csv',rows)
    print(summary)


if __name__=='__main__':
    run()
