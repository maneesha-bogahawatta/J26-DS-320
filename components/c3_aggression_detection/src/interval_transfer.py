"""Interval-censored first-response study using only previously released labels."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from src import forecast_pilot as fp
from src import crossfit_cpu as study

b,raw=fp.base,fp.raw
DEFAULT=Path('outputs/interval_transfer_20261219')


def auxiliaries(cache):
    train=[]
    for folder,feature,positive in [('rwf_negative_transfer_v1','embeddings',False),
             ('ut_transfer_20261218/1','features',True),('ut_transfer_20261218/2','features',True)]:
        cs,d,e=study.bundle(Path('outputs')/folder,directory=feature)
        for c in cs:
            k=c['video_id']
            if k in cache or c['role'] not in ('fit','external_evaluation'):
                raise ValueError(k)
            idx,x=b.P.features_for(c,d,e,pose=False)
            cache[k]=(c,idx,torch.from_numpy(x).double(),dict(contact_s=c['end'] if positive else None,
                           kind='action_start_proxy' if positive else 'rwf_normal'))
            train.append(k)
    if len(train)!=32:
        raise ValueError('Auxiliary set mismatch')
    return train


def representation(x):
    # Relative and absolute semantic information, no clock or file identity.
    a=x[:,:-1].chunk(2,dim=1)[0]
    z=a-a[0]
    motion,stats=fp.dynamics(x)
    return torch.cat([motion,F.normalize(z),a/5],1)


def first_loss(logits,before,target):
    # -log P(no earlier response, one or more responses in the target interval).
    hazard=F.softplus(logits)
    survival=(hazard*before).sum(1)
    mass=(hazard*target).sum(1)
    return survival-torch.log(-torch.expm1(-mass)+1e-12)


def event_margin(logits,early,target):
    # Approximate temporal smoothing with a causal truncated exponential kernel.
    w=logits.new_tensor([.0625,.0625,.125,.25,.5]).view(1,1,5)
    smooth=F.conv1d(F.pad(logits[:,None],(4,0),mode='replicate'),w)[:,0]
    confirmed=smooth.unfold(1,3,1).median(-1).values
    background=confirmed.masked_fill(~early[:,2:],-50.).amax(1)
    positive=confirmed.masked_fill(~target[:,2:],-50.).amax(1)
    # Penalise the single largest background excursion even on long recordings.
    return F.softplus(background)+torch.where(target[:,2:].any(1),
        F.softplus(-positive)+F.softplus(1+background-positive),0.)


def train(cache,bank,keys,mode):
    X=[]; E=[]; T=[]; groups=[]
    for k in keys:
        c,idx,x,l=cache[k]
        times=torch.tensor([c['records'][i]['t_s'] for i in idx],dtype=x.dtype)
        if l['contact_s'] is None:
            early=torch.ones_like(times,dtype=torch.bool)
            target=~early
            group=2
        else:
            lead=l['contact_s']-times
            early=lead>3
            target=(lead>=1)&(lead<=3)
            if mode=='margin':
                target=(lead>=1.2)&(lead<=2.8)
            if not target.any():
                continue
            group=int(l.get('kind')=='action_start_proxy')
        X.append(bank[k])
        E.append(early)
        T.append(target)
        groups.append(group)
    pad=lambda v:torch.nn.utils.rnn.pad_sequence(v,batch_first=True)
    early,target=pad(E),pad(T)
    g=torch.tensor(groups)
    # Keep one equal contribution per recording within each training domain.
    weights=torch.tensor([(.5,.2,.3)[v]/groups.count(v) for v in groups],dtype=torch.double)
    if len(set(groups))<3:
        weights=weights/weights.sum()
    z=torch.cat(X)
    mean=weights@torch.stack([a.mean(0) for a in X])
    z=z-mean
    # Linear model in the empirical feature span, with L2 regularization.
    gram=z@z.T
    alpha=z.new_zeros(len(z),requires_grad=True)
    bias=z.new_tensor(-3.,requires_grad=True)
    opt=torch.optim.LBFGS([alpha,bias],line_search_fn='strong_wolfe',max_iter=80)
    def closure():
        opt.zero_grad()
        score=gram@alpha
        logits=pad((score+bias).split([len(v) for v in X]))
        if mode=='margin':
            losses=event_margin(logits,early,target)
        elif mode=='interval':
            losses=first_loss(logits,early,target)
            losses=torch.where(g==2,(F.softplus(logits)*early).sum(1),losses)
        else:
            av=lambda mask,val:(mask*val).sum(1)/mask.sum(1).clamp_min(1)
            losses=av(early,F.softplus(logits))+av(target,F.softplus(-logits))
        obj=weights@losses+.01*alpha.dot(score)
        obj.backward()
        return obj
    opt.step(closure)
    return dict(train=keys,centre=mean,beta=(alpha.detach()@z),bias=bias.detach())


def score(cache,bank,keys,m):
    if set(keys)&set(m['train']):
        raise ValueError('overlap')
    cs=[];ls={};scores=[]
    for k in keys:
        c,idx,x,l=cache[k]
        logits=(bank[k]-m['centre'])@m['beta']+m['bias']
        if not torch.isfinite(logits).all():
            raise ValueError(k)
        vals=[None]*len(c['records'])
        for i,v in zip(idx,logits.sigmoid().tolist(),strict=True):
            vals[i]=v
        cs.append(c);ls[k]=l;scores.append(vals)
    return (cs,ls),scores


def calibrate(data,scores):
    # Feasible development thresholds must have zero control alarms.
    # Break zero-hit ties with the lowest feasible level, not silence.
    best=None
    for level in torch.sigmoid(torch.linspace(-12.,8.,101,dtype=torch.double)).tolist():
        s,_=raw.evaluate(data,scores,level)
        if not s['false_alarms']:
            quality=(s['timely'],s['stable'],-level)
            if best is None or quality>best[0]:
                best=(quality,level,s)
    if best is None:
        raise ValueError('No development operating point')
    return best[1:]


def add_normal(cache):
    from src.lock_splits import load_locked
    p=b.P
    locked={r['video_id']:r for r in load_locked(p.LOCKED)}
    receipt=raw.read(p.EMBEDDINGS/'encoding.json')
    if receipt['input_manifest_sha256']!=raw.sha256(p.SOURCE):
        raise ValueError('Feature manifest mismatch')
    groups={}
    fit,dev=[],[]
    for c in raw.read(p.SOURCE)['contexts']:
        k=c['video_id']
        if c['role'] not in ('fit','dev') or not k.startswith('n_'):
            continue
        r=locked[k]
        if r['split']!='train' or k in cache or groups.setdefault(r['leakage_group'],c['role'])!=c['role']:
            raise ValueError('Invalid negative split')
        idx,x=p.features_for(c,p.EMBEDDINGS,receipt,pose=False)
        if not len(idx):
            raise ValueError('No features')
        cache[k]=(c,idx,torch.from_numpy(x).double(),dict(contact_s=None,kind='training_normal',frame_interval_s=0.))
        (fit if c['role']=='fit' else dev).append(k)
    if (len(fit),len(dev))!=(23,7):
        raise ValueError('Unexpected negatives')
    return fit,dev


def run(out,normal=False,margin=False):
    roster,splits=b.split_plan()
    ctrl=b.assign(splits[0][3])
    cache=b.inputs(roster)
    aux=auxiliaries(cache)
    extra_dev=[]
    if normal:
        extra_fit,extra_dev=add_normal(cache)
        aux.extend(extra_fit)
    bank={k:representation(v[2]) for k,v in cache.items()}
    out.mkdir(parents=True,exist_ok=False)
    ref=b.DEFAULT/'comparison.json'
    raw.write_json(out/'plan.json',dict(folds=splits,controls=ctrl,reference=raw.sha256(ref),aux=aux,
        script=raw.sha256(Path(__file__)),extra_dev=extra_dev,new_manual_labels=False,development_only=True))
    names=['margin'] if margin else ['window','interval']
    for i,(fit,dev,held,controls) in enumerate(splits):
        dev=dev+extra_dev
        if set(fit+dev+aux)&set(held+controls) or set(fit+aux)&set(dev):
            raise ValueError('Overlap')
        for name in names:
            model=train(cache,bank,fit+aux,name)
            model['level'],model['dev']=calibrate(*score(cache,bank,dev,model))
            print(i,name,model['dev']['timely'],model['level'],flush=True)
            torch.save(model,out/f'{name}{i}.pt')
    rows={'V1':raw.read(ref)['records']['V1'],**{n:[] for n in names}}
    for i,(fit,dev,held,controls) in enumerate(splits):
        keys=held+ctrl[i]
        for name in names:
            model=torch.load(out/f'{name}{i}.pt',weights_only=True,map_location='cpu')
            if model['train']!=fit+aux:
                raise ValueError('train ids')
            _,rr=raw.evaluate(*score(cache,bank,keys,model),model['level'])
            b.validate(rr,roster,keys)
            rows[name].extend(dict(r,fold=i) for r in rr)
        b.validate([r for r in rows['V1'] if r['fold']==i],roster,keys)
    summary={}
    for name,rr in rows.items():
        s=b.aggregate(rr)
        for k,v in b.recount(rr,splits,roster).items():
            if abs(s[k]-v)>1e-7:
                raise ValueError('Recount mismatch')
        summary[name]=s
        print(name,s)
    raw.write_json(out/'comparison.json',dict(summary=summary,records=rows,exploratory=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--normal',action='store_true')
    parser.add_argument('--margin',action='store_true')
    torch.set_num_threads(3)
    args=parser.parse_args()
    run(args.out,args.normal,args.margin)
