"""Learn pairwise interaction contrasts across activities in the same UT recording."""
import json
import numpy as np
import torch
from src import interaction_views as view
from src.foundation_io import sha256,write_json

ROOT=view.ROOT/'models'
VARIANTS=('detail','original','blur')
PHASES=('active','pre')
PRIMARY='active_detail'
read=view.det.raw.read


def representation(x,name):
    if name=='original':
        return x[:,0]
    if name=='blur':
        return x[:,1]
    if name!='detail':
        raise ValueError(name)
    return x[:,0]-x[:,1]


def groups():
    out=[]
    folder=view.ROOT/'ut'
    receipt=read(folder/'plan.json')
    if receipt['script']!=sha256(view.__file__) or receipt['book']!=sha256(view.DATA/'labels.xls'):
        raise ValueError('UT inputs drifted')
    hashes=read(folder/'hashes.json')
    for k in sorted(receipt['source']):
        p=folder/(k+'.npz')
        if sha256(p)!=hashes[k]:
            raise ValueError(k)
        with np.load(p,allow_pickle=False) as z:
            x=z['x'].astype(float)
            meta=json.loads(str(z['meta']))
        if len(x)!=len(meta) or not np.isfinite(x).all():
            raise ValueError('Corrupt embedding')
        for uid,phase in sorted(set((r['uid'],r['phase']) for r in meta)):
            ix=[i for i,r in enumerate(meta) if r['uid']==uid and r['phase']==phase]
            r=meta[ix[0]]
            if r['key']!=k or any((meta[i]['frame']<r['start'])!=(phase=='pre') for i in ix):
                raise ValueError('Clock mismatch')
            out.append(dict(source=k,scene=r['scene'],uid=uid,phase=phase,y=int(r['action'] in (2,4,5)),
                        x=x[ix].mean(0)))
    return out


def fit(x,y,ids):
    # Matched comparisons remove sequence-specific additive features from the loss.
    delta,centres,used=[],[],[]
    for key in sorted(set(ids)):
        a=x[(ids==key)&(y==1)]
        b=x[(ids==key)&(y==0)]
        if len(a) and len(b):
            delta.append(torch.tensor((a[:,None]-b[None]).reshape(-1,x.shape[1])))
            centres.append((a.mean(0)+b.mean(0))/2)
            used.append(key)
    if len(used)<2:
        raise ValueError('Insufficient opposing actions')
    norm=float(np.sqrt(np.mean([float(d.square().sum(1).mean()) for d in delta])))
    if norm<1e-10:
        raise ValueError('No variance')
    w=torch.zeros(x.shape[1],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=60,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.stack([torch.nn.functional.softplus(-(d@w)/norm).mean() for d in delta]).mean()+.01*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    beta=w.detach().numpy()/norm
    return dict(beta=beta.tolist(),level=float(np.median(np.array(centres)@beta)),sources=used)


def rank(scores,y,ids):
    vs=[]
    for key in sorted(set(ids)):
        a=scores[(ids==key)&(y==1)]
        b=scores[(ids==key)&(y==0)]
        if len(a) and len(b):
            diff=a[:,None]-b[None]
            vs.append(float(((diff>0)+.5*(diff==0)).mean()))
    if not vs:
        raise ValueError('No paired sequences')
    return dict(mean=float(np.mean(vs)),n=len(vs),values=vs)


def run():
    torch.set_num_threads(1)
    data=groups()
    folder=view.ROOT/'ut'
    write_json(ROOT/'protocol.json',dict(inputs=sha256(folder/'hashes.json'),plan=sha256(folder/'plan.json'),
          code=sha256(__file__),primary=PRIMARY,base='rise',threshold='median training sequence midpoint',
          train='UT only',variants=VARIANTS,phases=PHASES,manual=False,missing='abstain',
          secondary='all original proposals with identical scoring and cooldown'))
    results,models={},{}
    for phase in PHASES:
        rows=[r for r in data if r['phase']==phase]
        y,ids,scene=[np.array([r[k] for r in rows]) for k in ('y','source','scene')]
        for variant in VARIANTS:
            name=phase+'_'+variant
            x=representation(np.stack([r['x'] for r in rows]),variant)
            scores=np.empty(len(x))
            for split in (0,1):
                train=scene!=split
                m=fit(x[train],y[train],ids[train])
                if set(m['sources'])&set(ids[~train]):
                    raise ValueError('Same source in training and testing')
                scores[~train]=x[~train]@m['beta']-m['level']
            models[name]=fit(x,y,ids)
            s=rank(scores,y,ids)
            results[name]=dict(s,positives=int(y.sum()),negatives=int((1-y).sum()),
                by_scene=[rank(scores[scene==j],y[scene==j],ids[scene==j])['mean'] for j in (0,1)])
            print(name,s['n'],round(s['mean'],4),results[name]['by_scene'])
    write_json(ROOT/'cross_scene.json',results)
    write_json(ROOT/'weights.json',models)
    write_json(ROOT/'frozen.json',{k:sha256(ROOT/k) for k in ('weights.json','protocol.json','cross_scene.json')})


if __name__=='__main__':
    run()
