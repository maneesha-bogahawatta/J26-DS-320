"""Future visual change as privileged training targets, never as an inference feature."""
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from src import bout_cache as bc, delivery_contrast as dc
from src.foundation_io import sha256,write_json,write_csv

d=bc.d
ROOT=bc.ROOT/'forecast'
MODES=('prefix','first','repeat')


def events(key,x,times,contact,group,checksum):
    p=bc.ROOT/(key+'.npz')
    if sha256(p)!=checksum:
        raise ValueError('Teacher changed')
    with np.load(p,allow_pickle=False) as z:
        by_id={int(i):v for i,v in zip(z['idx'],torch.from_numpy(z['x']).double(),strict=True)}
    for event in group['bouts']:
        onset=event['start']/group['fps']
        if event['first']:
            if abs(onset-contact)>1e-7 or max(times)>=contact:
                raise ValueError('Invalid first-contact alignment')
            clip=x
            lead=onset-torch.tensor(times,dtype=torch.double)
        else:
            clip=torch.stack([by_id[i] for i in event['prefix']])
            lead=torch.tensor([(event['start']-i)/group['fps'] for i in event['prefix']],dtype=torch.double)
        past=lead>3.2
        target=(lead>=1.2)&(lead<=3.2)
        if not past.any() or not target.any():
            raise ValueError('Insufficient history')
        baseline=F.normalize(clip[past][-5:]).mean(0)
        future=F.normalize(torch.stack([by_id[i] for i in event['active']])).mean(0)
        q=dc.change(clip)[target].mean(0)
        yield F.normalize(q,dim=0),F.normalize(future-baseline,dim=0)


def project(q,y,weights):
    # Dual ridge. The final scalar is the alignment of the predicted change with
    # the training-only mean contact direction. One total vote per recording.
    direction=F.normalize(weights@y,dim=0)
    a=weights.sqrt()[:,None]*q
    b=weights.sqrt()*(y@direction)
    coef=torch.linalg.solve(a@a.T+torch.eye(len(q),dtype=q.dtype),b)
    return F.normalize(a.T@coef,dim=0)


def fit(fit_keys,bank,groups,hashes,labels):
    pairs={}
    for k in fit_keys:
        if labels[k] is not None:
            x,t=bank[k]
            pairs[k]=list(events(k,x,t,labels[k],groups[k],hashes[k]))
    axes=[]
    for mode in MODES:
        seq=[]
        for group in pairs.values():
            values=group if mode=='repeat' else group[:1]
            seq.extend((a,a if mode=='prefix' else b,1./len(values)) for a,b in values)
        q,y,w=zip(*seq)
        axes.append(project(torch.stack(q),torch.stack(y),torch.tensor(w,dtype=torch.double)))
    return torch.stack(axes,dim=1),{k:len(v) for k,v in pairs.items()}


def scores(x,axes):
    # The inference interface has no contact time, source ID, frames from the future or labels.
    raw=dc.change(x)@axes
    return .65*raw+.35*raw[(torch.arange(len(raw))-1).clamp_min(0)]


def run():
    torch.set_num_threads(1)
    ref=d.OUT/'crossing/results.json'
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),roster=sha256(ref),primary='repeat',
        alternatives=MODES[:2],label='publisher contact and later fight restarts for training only',
        delay=.2,calibration='maximum development negative',exploratory=True))
    _,plan,_,cache,_,_=d.dt.prepare()
    groups=d.read(bc.ROOT/'plan.json')['groups']
    hashes=d.read(bc.ROOT/'hashes.json')
    records=d.read(ref)
    bank=d.backgrounds()
    labels={}
    for k,(c,_,x,l) in cache.items():
        labels[k]=l['contact_s']
        bank[k]=(x,[v['t_s'] for v in c['records']])
    results=[]
    for i in range(5):
        train,dev,held=d.dt.partitions(plan,i)
        axes,used=fit(train,bank,groups,hashes,labels)
        if set(used)&set(dev+held):
            raise ValueError('Teacher overlap')
        level=torch.stack([scores(bank[k][0],axes).amax(0) for k in dev if labels[k] is None]).amax(0)
        ck=ROOT/f'fold{i}.pt'
        if not ck.exists():
            torch.save(dict(axes=axes,level=level,train=train,dev=dev,used=used),ck)
        saved=torch.load(ck,weights_only=True)
        if not torch.equal(axes,saved['axes']) or not torch.equal(level,saved['level']):
            raise ValueError('Refit drift')
        print(i,len(used),sum(used.values()))
        for r in records:
            if r['fold']!=i:
                continue
            k=r['key']
            if k in train+dev or (k in cache and k not in held):
                raise ValueError(k)
            x,t=bank[k]
            if t!=r['times']:
                raise ValueError('Timestamp drift')
            vals=scores(x,axes)
            item={name:r[name] for name in ('key','contact','cohort','seconds','times','fold')}
            for j,mode in enumerate(MODES):
                item[mode+'_scores']=vals[:,j].tolist()
                item[mode]=d.alarms(t,item[mode+'_scores'],level[j].item())
            results.append(item)
    pos=[r for r in results if r['cohort']=='fight']
    neg=[r for r in results if r['cohort'] in ('main','extra','fresh')]
    if (len(pos),len(neg),len({r['key'] for r in results}))!=(26,68,113):
        raise ValueError('Cohort')
    table=[]
    for m in MODES:
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        count=sum(len(r[m]) for r in neg)
        table.append(dict(mode=m,hits=sum(1<=v<=3 for v in leads),hits200=sum(1.2<=v<=3.2 for v in leads),
            early=sum(v>3.2 for v in leads),late=sum(v<1.2 for v in leads),silent=26-len(leads),
            alarms=count,rate=count*3600/sum(r['seconds'] for r in neg),
            more19=sum(len(r[m]) for r in results if r['cohort']=='actor_only')))
    write_json(ROOT/'results.json',results)
    write_csv(ROOT/'summary.csv',table)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
