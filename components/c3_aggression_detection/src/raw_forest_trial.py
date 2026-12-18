"""Standalone CPU experiment on the fixed raw-study roster."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src import raw_trial_cpu as raw


def describe(x):
    a=x.numpy()
    mean=a.mean(2)
    base=np.concatenate((mean,a.std(2),a.max(2),a[:,:,3:].mean(2)-a[:,:,:3].mean(2)),axis=1)
    previous=np.cumsum(mean.astype(np.float64),axis=0)/np.arange(1,len(a)+1)[:,None]
    return np.column_stack([base,mean-previous]).astype(np.float32)


def tree(x,y,idx,rng,depth=0):
    labels=y[idx]
    prob=float((labels.sum()+1)/(len(idx)+2))
    if depth>=10 or len(idx)<20 or labels.min()==labels.max():
        return prob
    cols=rng.choice(x.shape[1],18,replace=False)
    block=x[np.ix_(idx,cols)]
    split=rng.integers(0,len(idx),size=len(cols))
    cut=block[split,np.arange(len(cols))]
    left=block<cut
    n=left.sum(0)
    m=len(idx)-n
    pos=(labels[:,None]*left).sum(0)
    gain=np.where((n>=8)&(m>=8),pos**2/np.maximum(n,1)+
                  (labels.sum()-pos)**2/np.maximum(m,1),-1.)
    best=gain.argmax()
    if gain[best]<=labels.sum()**2/len(idx):
        return prob
    choose=left[:,best]
    return [int(cols[best]),float(cut[best]),tree(x,y,idx[choose],rng,depth+1),
            tree(x,y,idx[~choose],rng,depth+1)]


def fit(source):
    values,targets=source[2:]
    x=np.vstack([describe(v) for v in values.values()])
    y=np.concatenate([v.numpy() for v in targets.values()])
    pos=np.flatnonzero(y==1)
    neg=np.flatnonzero(y==0)
    if not len(pos) or not len(neg):
        raise ValueError('Both classes required')
    forest=[]
    for seed in (103,211,307):
        rng=np.random.default_rng(seed)
        for _ in range(64):
            idx=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(pos),replace=False)]
            forest.append(tree(x,y,idx,rng))
    return forest


def score(forest,x):
    sums=np.zeros(len(x))
    def visit(node,rows):
        if not len(rows):
            return
        if isinstance(node,float):
            sums[rows]+=node
            return
        col,cut,a,b=node
        mask=x[rows,col]<cut
        visit(a,rows[mask])
        visit(b,rows[~mask])
    for t in forest:
        visit(t,np.arange(len(x)))
    return sums/len(forest)


def predict(forest,source):
    parts=[describe(v) for v in source[2].values()]
    s=score(forest,np.vstack(parts))
    return [a.tolist() for a in np.split(s,np.cumsum([len(v) for v in parts])[:-1])]


def paired_rank(source,scores):
    values=[]
    for c,p in zip(source[0],scores,strict=True):
        t=source[1][c['video_id']]['contact_s']
        if t is None:
            continue
        dt=t-np.array([r['t_s'] for r in c['records']])
        a=np.array(p)[(dt>=1.1)&(dt<=2.9)]
        b=np.array(p)[dt>=3.2]
        if len(a) and len(b):
            delta=a[:,None]-b[None,:]
            values.append(float((delta>0).mean()+.5*(delta==0).mean()))
    return dict(sources=len(values),mean=float(np.mean(values)) if values else None)


def audit(grid):
    return dict(settings=len(grid),best_with_at_most_one=max(r['timely'] for r in grid if r['false_alarms']<=1),
                best_unrestricted=max(r['timely'] for r in grid),
                fewest_alarms_at_any_hit=min((r['false_alarms'] for r in grid if r['timely']),default=None))


def run(out):
    plan=raw.read(raw.ROOT/'plan.json')
    if raw.sha256(raw.LOCK)!=plan['locked'] or raw.sha256(raw.REFERENCE)!=plan['reference']:
        raise ValueError('Source data changed')
    if out.exists():
        raise FileExistsError(out)
    training,dev=[raw.load(plan['rows'],k) for k in ('fit','dev')]
    forest=fit(training)
    scores=predict(forest,dev)
    chosen,grid=raw.select(dev,scores,1)
    diagnosis={k:audit(raw.read(raw.ROOT/k/'development.json')['grid']) for k in ('run','spatial')}
    diagnosis.update(forest=audit(grid),train_rank=paired_rank(training,predict(forest,training)),
                     development_rank=paired_rank(dev,scores))
    print(diagnosis,flush=True)
    out.mkdir(parents=True,exist_ok=False)
    raw.write_json(out/'development.json',dict(choice=chosen,grid=grid,diagnosis=diagnosis))
    raw.write_json(out/'forest.json',dict(trees=forest,plan=raw.sha256(raw.ROOT/'plan.json')))
    validation=raw.load(plan['rows'],'eval')
    stats,records=raw.evaluate(validation,predict(forest,validation),chosen['level'])
    for r in records:
        r['proxy_time_s']=r.pop('contact_s')
    summary={}
    for folder in ('run','spatial'):
        old=raw.read(raw.ROOT/folder/'comparison.json')
        def roster(rr):
            return [(r['source'],r['start_s'],r['end_s'],r['proxy_time_s']) for r in rr]
        if roster(old['records'])!=roster(records):
            raise ValueError('Different evaluation clips')
        for k,v in old['summary'].items():
            summary[folder if k=='scratch' else k]=v
    summary['forest']=stats
    raw.write_json(out/'comparison.json',dict(summary=summary,records=records,
                  verified_contact=False,locked_test_used=False))
    print('Development',chosen,'Evaluation',stats,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=raw.ROOT/'forest')
    torch.set_num_threads(3)
    run(parser.parse_args().out)
