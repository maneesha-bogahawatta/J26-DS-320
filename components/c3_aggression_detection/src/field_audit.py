"""Independent first-crossing recount and comparison with existing delivery models."""
import numpy as np
import torch
from src import field_trial as trial
from src.foundation_io import write_csv,write_json,sha256

d=trial.d
ROOT=trial.ROOT


def recount(row,mode,level,delay=.2):
    times=np.asarray(row['times'])
    scores=np.asarray(row[mode+'_scores'])
    emitted=[]
    for t in times[scores>level]:
        if not emitted or t-emitted[-1]>=5.-1e-9:
            emitted.append(float(t))
    if emitted!=row[mode]:
        raise ValueError('Replay mismatch')
    result=dict(key=row['key'],mode=mode,cohort=row['cohort'],valid=len(times),
                total=row['total'],alarms=len(emitted),lead=None,available=0,
                rankable=False,timely=False)
    if row['contact'] is not None:
        leads=row['contact']-times-delay
        target=(leads>=1)&(leads<=3)
        result['available']=int(target.sum())
        result['rankable']=bool(target.any() and scores[target].max()>scores[leads>3].max(initial=-np.inf))
        if emitted:
            result['lead']=row['contact']-emitted[0]-delay
            result['timely']=1<=result['lead']<=3
    return result


def run():
    data=d.read(ROOT/'records.json')
    models=[torch.load(ROOT/f'fold{i}.pt',weights_only=True) for i in range(5)]
    audit=[]
    for row in data:
        state=models[row['fold']]
        if row['key'] in state['train']+state['dev']+state['excluded']:
            raise ValueError('Source overlap')
        for mode in trial.MODES:
            audit.append(recount(row,mode,state['models'][mode]['level']))
    write_csv(ROOT/'audit.csv',audit)
    print('Exclusions',[(len(s['train']),s['excluded']) for s in models])
    for mode in trial.MODES:
        pos=[x for x in audit if x['mode']==mode and x['cohort']=='fight']
        neg=[x for x in audit if x['mode']==mode and x['cohort'] in ('main','extra','fresh')]
        print(mode,'timely',[r['key'] for r in pos if r['timely']],'rankable',sum(r['rankable'] for r in pos),
              'paired negatives',len(neg),sum(r['alarms'] for r in neg),
              'valid',sum(r['valid'] for r in neg),'total',sum(r['total'] for r in neg))
    baseline={r['key']:r for r in d.read(d.OUT/'crossing/results.json')}
    available={r['key']:r for r in audit if r['mode']=='full'}
    paired=[]
    for k,r in baseline.items():
        if r['contact'] is None:
            continue
        target=[t for t in r['times'] if 1<=r['contact']-t-.2<=3]
        paired.append(dict(key=k,target=len(target),usable=available[k]['available']))
    write_json(ROOT/'coverage.json',paired)
    if not all(r['usable']<=r['target'] for r in paired):
        raise ValueError('Clock mismatch')


if __name__=='__main__':
    run()
