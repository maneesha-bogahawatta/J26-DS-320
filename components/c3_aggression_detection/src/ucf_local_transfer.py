"""Apply the frozen fold-zero spatial models without UCF calibration."""
import numpy as np
import torch
from src import local_contrast_confirm as rule,ucf_motion_bank as bank
from src.foundation_io import sha256,write_json,write_csv

lc=rule.lc
read=lc.read
ROOT=lc.ROOT/'ucf'


def main():
    torch.set_num_threads(1)
    base=bank.transfer.ROOT
    source=base/'plan.json'
    checks=read(bank.ROOT/'hashes.json')
    head=lc.ROOT/'fold0.pt'
    state=torch.load(head,map_location='cpu',weights_only=True)
    items=read(source)['items']
    write_json(ROOT/'plan.json',dict(roster=sha256(source),code=sha256(__file__),
        model=sha256(head),motion=sha256(bank.ROOT/'hashes.json'),proxy=True,fold=0))
    rows=[]
    for item in items:
        k=item['key']
        p=bank.ROOT/(k+'.npz')
        if k in state['train']+state['dev'] or sha256(p)!=checks[k]:
            raise ValueError(k)
        trace=read(base/(k+'.json'))
        times=[x['t'] for x in trace]
        with np.load(p,allow_pickle=False) as z:
            if str(z['digest'])!=item['digest'] or max(times)>=item['end']:
                raise ValueError('Mismatch')
            data=lc.lf.extract(z,z,times)
            signals=[(r['t'],s,None,r['appearance'],r['margin']) for s,r in zip(z['flow_scene'],trace,strict=True)]
        row=bank.transfer.evaluate(item,trace)
        row.update(lc.predict(data,state))
        row.update(rule.confirm(row['relative'],signals))
        row['usable']=len(data[0])
        row['target']=sum(1<=item['end']-t<=3 for t in data[0]) if item['onset'] else None
        rows.append(row)
    stats=[]
    for key in ('v1','crowd',*lc.lf.MODES,'confirmed','sustained'):
        pos=[r for r in rows if r['onset'] is not None]
        neg=[r for r in rows if r['onset'] is None]
        leads=[r['onset']-r[key][0] for r in pos if r[key]]
        n=sum(len(r[key]) for r in neg)
        stats.append(dict(method=key,timely=sum(1<=v<=3 for v in leads),early=sum(v>3 for v in leads),
            late=sum(v<1 for v in leads),silent=len(pos)-len(leads),alarms=n,
            rate=n*3600/sum(r['seconds'] for r in neg)))
    write_json(ROOT/'events.json',rows)
    write_csv(ROOT/'summary.csv',stats)
    print(stats)
    print([(r['key'],r['target']) for r in pos])


if __name__=='__main__':
    main()
