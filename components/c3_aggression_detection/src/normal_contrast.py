"""A matched negative for every training source, with a fixed ridge ranking objective."""
import numpy as np
import torch
import torch.nn.functional as F
from src import normal_sections as ns, omission_fit as fit
from src.foundation_io import sha256,write_json,write_csv

OUT=ns.OUT/'contrast'
read=ns.pc.read
MODES=('short','expanded')


def inputs(x):
    return ns.pc.cp.vm.am.relative(F.normalize(x.double()))


def train(positives,negatives):
    # Select a hard normal from each negative recording for each fight.
    # Use the closest three distinct recordings. One contrast per fight.
    if len(negatives)<3 or not torch.isfinite(positives).all():
        raise ValueError('Invalid training bank')
    matched=[]
    for section_bank in negatives:
        idx=(positives@section_bank.T).argmax(1)
        matched.append(section_bank[idx])
    options=torch.stack(matched,dim=1)
    hits=(options*positives[:,None]).sum(2).topk(3,dim=1).indices
    controls=options[torch.arange(len(positives))[:,None],hits].mean(1)
    delta=positives-controls
    eye=torch.eye(len(positives),dtype=positives.dtype)
    w=delta.T@torch.linalg.solve(delta@delta.T+eye,torch.ones(len(positives),dtype=positives.dtype))
    return w,.5*(positives+controls).mean(0)@w


def refit(plan,bank):
    sections=read(ns.OUT/'receipt.json')
    short={}
    expanded={}
    for k,h in sections.items():
        path=ns.OUT/(k+'.npz')
        if sha256(path)!=h:
            raise ValueError('Feature drift')
        short[k]=inputs(bank[k][0])[3:]
        with np.load(path) as z:
            expanded[k]=torch.cat([short[k]]+[inputs(torch.from_numpy(z[j]))[3:] for j in z.files])
    models=[]
    for i in range(5):
        a,f,_=ns.pc.states(i)
        train_ids,dev,test=fit.d.dt.partitions(plan,i)
        if (train_ids!=f['train'] or set(sections)-set(train_ids) or set(train_ids)&set(dev+test)):
            raise ValueError('Source overlap')
        pos=a['refs']['positive']
        m={}
        for mode,source in zip(MODES,[short,expanded]):
            w,b=train(pos,list(source.values()))
            m[mode]=dict(w=w.tolist(),b=b.item())
        write_json(OUT/f'fold{i}.json',dict(heads=m,train=train_ids,normal=sorted(sections)))
        models.append(m)
    return models


def query(x,times,scenes,t):
    j=times.index(t)
    i=j
    while i>0 and j-i<7 and scenes[i]==scenes[i-1] and times[i]-times[i-1]<=1:
        i-=1
    return inputs(x[i:j+1])[-1]


def run():
    torch.set_num_threads(1)
    plan,_,bank,_=fit.prepare()
    write_json(OUT/'plan.json',dict(code=sha256(__file__),normal=sha256(ns.OUT/'receipt.json'),
        primary='expanded',ablation='short',threshold='training midpoint',gate='original proposal frame'))
    models=refit(plan,bank)
    bank.update(fit.d.backgrounds())
    rows=[]
    def test(k,fold,proposals,alerts,contact,assigned):
        if not proposals:
            return
        x,times=bank[k]
        with np.load(ns.pc.fc.ROOT/(k+'.npz')) as z:
            scenes=z['segment']
        if contact is not None and k not in fit.d.dt.partitions(plan,fold)[2]:
            raise ValueError('Fold leakage')
        for t,u in zip(proposals,alerts,strict=True):
            q=query(x,times,scenes,t)
            row=dict(key=k,fold=fold,proposal=t,alert=u,assigned=assigned,lead=None if contact is None else contact-u)
            for name,h in models[fold].items():
                row[name]=float(q@torch.tensor(h['w'],dtype=q.dtype)-h['b'])
            rows.append(row)
    controls=read(ns.pc.OUT/'plan.json')['rows']
    for r in controls:
        k=r['key']
        q=read(fit.common.OUT/(k+'.json'))
        for i in range(5):
            test(k,i,q['base'][i],q['alerts'][i],None,r['fold']==i)
    fights=[r for r in read(ns.pc.pp.pc.OUT/'recount.json')['rows'] if r['contact'] is not None]
    for r in fights:
        test(r['key'],r['fold'],r['base'],r['delayed'],r['contact'],True)
    if len(fights)!=26 or len(controls)!=68 or len(rows)!=39:
        raise ValueError('Incomplete replay')
    table=[]
    hours=sum(r['seconds'] for r in controls)/3600
    for mode in ('original',*MODES):
        kept=[r for r in rows if mode=='original' or r[mode]>0]
        neg=[r for r in kept if r['lead'] is None]
        leads=[r['lead'] for r in kept if r['lead'] is not None]
        counts=[sum(r['fold']==i for r in neg) for i in range(5)]
        table.append(dict(mode=mode,timely=sum(1<=v<=3 for v in leads),early=sum(v>3 for v in leads),
                     late=sum(v<1 for v in leads),silent=26-len(leads),assigned=sum(r['assigned'] for r in neg),
                     counts=counts,mean_rate=len(neg)/(5*hours),worst_rate=max(counts)/hours))
    write_csv(OUT/'scores.csv',rows)
    write_csv(OUT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    run()
