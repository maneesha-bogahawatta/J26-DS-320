"""Re-evaluate all heads on common, observed time pairs. Bootstrap by source."""
import numpy as np
import torch

from src import local_flow_matched as m
from src.foundation_io import write_csv,write_json,sha256

t=m.t


def interval(x):
    x=np.asarray(x,float)
    # Descriptive only. Fixed out-of-fold predictions are not refitted here.
    means=np.random.default_rng(52).choice(x,(50000,len(x))).mean(1)
    return dict(sources=len(x),mean=float(x.mean()),above_half=int((x>.5).sum()),
                bootstrap95=np.quantile(means,[.025,.975]).tolist())


def run():
    torch.set_num_threads(1)
    protocol,_,cache,_,_,local,_=t.prepare(False)
    src=t.RAW.read(m.OUT/'results.json')
    tar=t.RAW.read(t.ROOT/'results.json')
    old=t.RAW.read(t.ROOT/'frozen.json')
    new=t.RAW.read(m.OUT/'frozen.json')
    pairs=[]
    for i in range(5):
        held=protocol['plan']['folds'][i][2]
        models={}
        for name in ['motion','paired','positive']:
            folder,hashes=(t.ROOT,old) if name=='motion' else (m.OUT,new)
            p=folder/f'{name}{i}.pt'
            if sha256(p)!=hashes[p.name]:
                raise ValueError('Drift')
            models[name]=torch.load(p,map_location='cpu',weights_only=True)
            if set(held)&set(models[name]['train']):
                raise ValueError('Overlap')
        for k in held:
            x=local[k]
            scores={name:m.predict(x,models[name])[0] for name in ['paired','positive']}
            scores['motion']=x@models['motion']['beta']+models['motion']['bias']
            score_row=dict(source=k,fold=i)
            seconds=cache[k][3]['contact_s']-np.array([v['t_s'] for v in cache[k][0]['records']])
            for name,values in scores.items():
                summary=m.a.ordering(values.numpy(),seconds,x[:,0].numpy()>0)
                score_row[name]=summary['supported_pairs']
                score_row['target_with_support']=summary['target_supported']
                score_row['earlier_with_support']=summary['early_supported']
            pairs.append(score_row)
    eligible=[r for r in pairs if r['motion'] is not None]
    if len(pairs)!=26 or any(any((r[k] is None)!=(r['motion'] is None) for k in ['positive','paired']) for r in pairs):
        raise ValueError('Coverage mismatch')
    coverage={k:interval([r[k] for r in eligible]) for k in ['motion','paired','positive']}
    for name in ['positive','paired']:
        coverage[name+'_minus_motion']=interval([r[name]-r['motion'] for r in eligible])
        coverage[name+'_minus_motion'].pop('above_half')
    table=[]
    for name,rows in {**tar['records'],**src['records']}.items():
        s=t.audit.first_stats(rows,set())
        extra=t.RAW.read(t.extra.extra.OUT/'results.json')['summary'][name]['count'] if name in ('V1','rise') else sum(
            len(r['warnings']) for r in {**tar['additional'],**src['additional']}[name])
        table.append(dict(method=name,timely=s['timely'],recall=s['recall'],early=s['premature'],late=s['late'],
                          silent=s['silent'],early_total=s['pre_window_alarms'],delayed_200ms=s['delay_hits']['200'],
                          control_alarms=s['false_alarms'],per_hour=s['per_hour'],extra_alarms=extra,extra_per_hour=extra*3600/1064))
    write_csv(m.OUT/'all_models.csv',table)
    write_csv(m.OUT/'visibility_matched.csv',pairs)
    write_json(m.OUT/'intervals.json',coverage)
    print(coverage)


if __name__=='__main__':
    run()
