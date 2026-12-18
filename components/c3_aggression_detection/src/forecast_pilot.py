"""Offline, grouped, causal change forecasting. No new manual labels."""
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
from src import redid26_kernel_cv as base
from src.redid26_rank_audit import auc

raw=base.raw
DEFAULT=Path('outputs/forecast_pilot_20261219')


def history(z,lag):
    return z[(torch.arange(len(z))-lag).clamp_min(0)]


def dynamics(x):
    z=x[:,:-1].chunk(2,dim=1)[0].double()
    delta=[z-history(z,i) for i in (1,3,6)]
    vel=delta[0]
    level=torch.stack([v.norm(dim=1) for v in delta],1)
    turn=torch.stack([F.cosine_similarity(vel,history(vel,i)) for i in (1,2,3)],1)
    trend=torch.cat([torch.log1p(level),turn],1)
    direction=torch.cat([F.normalize(v) for v in delta],1)
    return torch.cat([direction,trend*.25],1),trend


def fit_future(bank,keys):
    # Predict a trajectory of displacement statistics, supervised by later
    # samples in training recordings only. Balance recordings, not windows.
    xs,ys=[],[]
    for k in keys:
        x,t=bank[k]
        if len(x)<=6:
            continue
        n=len(x)-4
        xs.append(x[:n])
        ys.append(torch.cat([t[h:h+n] for h in (1,2,4)],1))
    if not xs:
        raise ValueError('No forecast training pairs')
    w=torch.cat([x.new_full((len(x),),1/len(x)) for x in xs])
    x,y=torch.cat(xs),torch.cat(ys)
    mx,my=w@x/w.sum(),w@y/w.sum()
    x=(x-mx)*w.sqrt()[:,None]
    y=(y-my)*w.sqrt()[:,None]
    g=x@x.T
    g.diagonal().add_(.1)
    return mx,my,x.T@torch.linalg.solve(g,y)


def transform(pair,forecast):
    x,t=pair
    if forecast is None:
        return x
    mx,my,A=forecast
    future=(x-mx)@A+my
    # Delayed errors use the prediction made h steps ago.
    errors=[]
    for h,past in zip((1,2,4),future.chunk(3,dim=1)):
        err=t-history(past,h)
        err[:h]=0
        errors.append(err)
    return torch.cat([x,.4*(future-my),.4*torch.cat(errors,1)],1)


def labels(item):
    c,indices,_,label=item
    onset=label['contact_s']
    if onset is None:
        return torch.zeros(len(indices),dtype=torch.int64)
    return torch.tensor([1 if 1.1<=t<=2.9 else 0 if t>3.1 else -1
                         for t in (onset-c['records'][i]['t_s'] for i in indices)])


def train(cache,bank,keys,augmented):
    forecast=fit_future(bank,keys) if augmented else None
    groups=[]
    for k in keys:
        x=transform(bank[k],forecast)
        y=labels(cache[k])
        groups.append((x[y==1],x[y==0]))
    pos=[a for a,b in groups if len(a)]
    neg=[b for a,b in groups if len(b)]
    if not pos or not neg:
        raise ValueError('Missing class')
    # Source-balanced logistic loss plus within-source pairwise ranking.
    x=torch.cat(pos+neg)
    y=torch.cat([x.new_full((len(v),),sign) for sign,g in [(1,pos),(-1,neg)] for v in g])
    weight=torch.cat([x.new_full((len(v),),.5/(len(g)*len(v))) for g in (pos,neg) for v in g])
    centre=weight@x
    pairs=[(a,b) for a,b in groups if len(a)*len(b)]
    beta=x.new_zeros(x.shape[1],requires_grad=True)
    bias=x.new_zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([beta,bias],max_iter=50,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad()
        risk=weight@F.softplus(-y*((x-centre)@beta+bias))
        rank=torch.stack([F.softplus((b@beta)[None,:]-(a@beta)[:,None]).mean() for a,b in pairs]).mean()
        value=risk+.5*rank+.01*beta.square().sum()
        value.backward()
        return value
    opt.step(loss)
    return dict(forecast=forecast,centre=centre,beta=beta.detach(),bias=bias.detach(),train=keys)


def predict(cache,bank,keys,m):
    if set(keys)&set(m['train']):
        raise ValueError('Training overlap')
    contexts,labels_,scores=[],{},[]
    for k in keys:
        c,indices,_,lab=cache[k]
        x=transform(bank[k],m['forecast'])
        values=((x-m['centre'])@m['beta']+m['bias']).sigmoid()
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite prediction')
        s=[None]*len(c['records'])
        for i,v in zip(indices,values.tolist(),strict=True):
            s[i]=v
        contexts.append(c)
        labels_[k]=lab
        scores.append(s)
    return (contexts,labels_),scores


def select(data,scores,legacy=False):
    trials=[]
    if legacy:
        grid=[i/100 for i in range(1,101)]
    else:
        # The first confirmed decision can change only at a smoothed
        # development score. Exclude settings with no decision on any source.
        _,log=raw.replay(data[0],scores,data[1],.5,scene_identity=True)
        grid=sorted({r['smoothed_score'] for r in log if r['smoothed_score'] is not None})
    for level in grid:
        s,_=raw.evaluate(data,scores,level)
        if not legacy and s['silent']==s['events']:
            continue
        if s['false_alarms']==0:
            trials.append((s['timely'],s['stable'],-s['premature']-s['late'],level))
    if not trials:
        # Record infeasibility separately. No fallback tuned on evaluation.
        return None
    return max(trials)[-1]


def bank_for(cache):
    for c,indices,x,l in cache.values():
        t=[c['records'][i]['t_s'] for i in indices]
        if not t or any(not 0<b-a<=.6 for a,b in zip(t,t[1:])):
            raise ValueError('Discontinuous cache '+c['video_id'])
    return {k:dynamics(v[2]) for k,v in cache.items()}


def run(out,legacy=False):
    roster,splits=base.split_plan()
    controls=base.assign(splits[0][3])
    cache=base.inputs(roster)
    bank=bank_for(cache)
    out.mkdir(parents=True,exist_ok=False)
    ref=base.DEFAULT/'comparison.json'
    raw.write_json(out/'plan.json',dict(folds=splits,controls=controls,reference=raw.sha256(ref),
        raw_sha=raw.sha256(Path(__file__)),variants=['rank','forecast'],legacy=legacy,manual_labels_added=False))
    for i,(fit,dev,held,ctrl) in enumerate(splits):
        if set(fit+dev)&set(held+ctrl) or set(fit)&set(dev):
            raise ValueError('Overlap')
        for name in ('rank','forecast'):
            m=train(cache,bank,fit,name=='forecast')
            m['threshold']=select(*predict(cache,bank,dev,m),legacy=legacy)
            print(i,name,m['threshold'],flush=True)
            torch.save(m,out/f'{name}{i}.pt')
    rows={'V1':raw.read(ref)['records']['V1'],'rank':[],'forecast':[]}
    quality={'forecast':{},'rank':{}}
    for i,(fit,dev,held,ctrl) in enumerate(splits):
        keys=held+controls[i]
        for name in rows:
            if name!='V1':
                m=torch.load(out/f'{name}{i}.pt',weights_only=True,map_location='cpu')
                if m['train']!=fit:
                    raise ValueError('Incorrect fold')
                data,scores=predict(cache,bank,keys,m)
                for k,vals in zip(held,scores):
                    c,idx,_,l=cache[k]
                    lead=[l['contact_s']-c['records'][j]['t_s'] for j in idx]
                    quality[name][k]=auc([vals[j] for j in idx],[1 if 1<=d<=3 else 0 if d>3 else -1 for d in lead])
                _,rr=raw.evaluate(data,scores,m['threshold'] if m['threshold'] is not None else 1.000001)
                rows[name].extend(dict(r,fold=i) for r in rr)
            base.validate([r for r in rows[name] if r['fold']==i],roster,keys)
    summaries={}
    for name,rr in rows.items():
        s=base.aggregate(rr)
        for k,v in base.recount(rr,splits,roster).items():
            if abs(s[k]-v)>1e-7:
                raise ValueError('Recount mismatch')
        summaries[name]=s
        print(name,s)
    raw.write_json(out/'comparison.json',dict(summary=summaries,records=rows,quality=quality,exploratory=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT.with_name(DEFAULT.name+'_active'))
    p.add_argument('--legacy',action='store_true')
    torch.set_num_threads(3)
    args=p.parse_args()
    run(args.out,args.legacy)
