"""Check bounded prefix scoring, paired controls and decoder sensitivity."""
import numpy as np
import torch
from src import peer_filter as pf
from src.foundation_io import sha256,write_json,read_csv

pt=pf.pt


def run():
    torch.set_num_threads(1)
    _,_,bank,_=pt.tr.fit.prepare()
    bank.update(pt.tr.fit.d.backgrounds())
    controls={r['key']:r['seconds'] for r in pt.read(pt.tr.pc.OUT/'plan.json')['rows']}
    flagged=pt.read(pt.tr.pc.OUT/'decode.json')['flagged']
    points=read_csv(pf.OUT/'points.csv')
    checks=pt.read(pt.tr.pc.fc.ROOT/'hashes.json')
    levels={(i['fold'],i['model']):i['level'] for i in pt.read(pf.OUT/'report.json')['levels']}
    alarm_set={(r['fold'],r['key'],t,n) for r in pt.read(pt.OUT/'events.json') for n in pt.MODES
               for t in r['motion_only_guard']}
    for point in points:
        k,t,n,i=point['key'],float(point['t']),point['model'],int(point['fold'])
        alarm_set.remove((i,k,t,n))
        state=pt.read(pt.OUT/f'fold{i}.json')
        raw,times=bank[k]
        j=times.index(t)
        sl=slice(max(0,j-23),j+1)
        p=pt.tr.pc.fc.ROOT/(k+'.npz')
        if checks[k]!=sha256(p) or k in state['train']+state['dev']:
            raise ValueError('Source drift')
        with np.load(p) as z:
            data=pt.tr.features(raw[sl],z['segment'][sl].tolist(),times[sl])
        proto={key:torch.tensor(x,dtype=torch.double) for key,x in state['prototypes'].items()}
        x,v=pf.pw.features(data,proto)
        score=pf.pw.scores(x,v,torch.tensor(state['weights'][n],dtype=torch.double))[-1].item()
        if (not np.isclose(score,float(point['score'] or '-inf'),atol=1e-9,rtol=0)
            or (score>=levels[i,n])!=(point['ok']=='True')):
            raise ValueError('Bounded replay drift')
    if alarm_set:
        raise ValueError('Missing alarm')
    report=[]
    for skip in ([],flagged):
        keys=[k for k in controls if k not in skip]
        hours=np.array([controls[k]/3600 for k in keys])
        draws=np.random.default_rng(445).integers(len(keys),size=(10000,len(keys)))
        for n in pt.MODES:
            branch=[r for r in points if r['model']==n]
            base=np.array([sum(r['key']==k for r in branch) for k in keys])
            filtered=np.array([sum(r['key']==k and r['ok']=='True' for r in branch) for k in keys])
            change=(filtered-base)[draws].sum(1)/(5*hours[draws].sum(1))
            report.append(dict(skip=skip,mode=n,base=float(base.sum()/(5*hours.sum())),
                filtered=float(filtered.sum()/(5*hours.sum())),change=np.quantile(change,[.025,.975]).tolist()))
    write_json(pf.OUT/'recount.json',dict(code=sha256(__file__),checked=len(points),rates=report))
    print(len(points),report)


if __name__=='__main__':
    run()
