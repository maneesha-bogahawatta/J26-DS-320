"""Recording-excluded similarity features for first-warning ranking."""
import torch
from torch.nn import functional as F


def masks(t,contact):
    lead=contact-torch.as_tensor(t,dtype=torch.double)
    if not torch.isfinite(lead).all() or (lead<=0).any():
        raise ValueError('Not a precontact stream')
    return lead>3,(lead>=1)&(lead<=3)


def blocks(z):
    # CLIP change over long, short and previous intervals.
    return F.normalize(z.reshape(len(z),3,-1),dim=-1)


def prototype(data,t,contact):
    z,valid,_=data
    before,target=masks(t,contact)
    if not (target & valid).any():
        return None
    x=blocks(z)
    p=x[target & valid].mean(0)
    if (before & valid).any():
        p=p-x[before & valid].mean(0)
    return F.normalize(p,dim=-1)


def features(data,prototypes,omit=None):
    z,valid,reset=data
    bank=[p for k,p in prototypes.items() if k!=omit]
    if len(bank)<3 or not torch.isfinite(z).all():
        raise ValueError('Insufficient or invalid history')
    dot=torch.einsum('tcd,ncd->tcn',blocks(z),torch.stack(bank))
    votes=[dot.mean(2),dot.topk(3,dim=2).values.mean(2),dot.std(2,unbiased=False)]
    current=torch.cat(votes,1)
    # A same-scene reference ending two ticks before the current decision.
    idx=torch.arange(len(z))
    start=torch.where(reset|~valid,idx,0).cummax(0).values
    left=torch.maximum(start,(idx-11).clamp_min(0))
    right=torch.maximum(left,idx-1)
    prefix=F.pad((current*valid[:,None]).cumsum(0),(0,0,1,0))
    n=F.pad(valid.long().cumsum(0),(1,0))
    count=(n[right]-n[left])[:,None]
    baseline=(prefix[right]-prefix[left])/count.clamp_min(1)
    delta=torch.where(count>=2,current-baseline,0.)
    usable=valid & valid.roll(1) & ~reset
    usable[0]=False
    return torch.cat([current,delta],1),usable


def scores(x,usable,w):
    raw=x@w
    return torch.where(usable,torch.minimum(raw,raw.roll(1)),-torch.inf)


def objective(target,earlier,normal,penalize):
    # Each fight casts one vote regardless of its duration.
    base=F.softplus(1+normal[None,:]-target[:,None]).mean()
    if penalize:
        base=base+F.softplus(1+earlier-target).mean()
    return base


def fit(pos,neg,penalize):
    if len(pos)<3 or len(neg)<3:
        raise ValueError('Not enough sources')
    # Scale from training controls. Development and held recordings have no role.
    scale=torch.stack([x[valid].square().mean(0) for x,valid in neg if valid.any()]).mean(0).sqrt().clamp_min(.005)
    w=torch.zeros_like(scale,requires_grad=True)
    # Positive initial direction breaks ties in max pooling.
    with torch.no_grad():
        w[:3]=.1
    opt=torch.optim.Adam([w],lr=.035)
    for _ in range(100):
        opt.zero_grad()
        target,prior=[],[]
        for x,usable,before,window in pos:
            s=scores(x,usable,w/scale)
            if not (usable&window).any():
                raise ValueError('Empty target')
            target.append(s[window].max())
            prior.append(s[before].max() if (usable&before).any() else s.new_tensor(-torch.inf))
        rivals=torch.stack([scores(x,usable,w/scale).max() for x,usable in neg])
        loss=objective(torch.stack(target),torch.stack(prior),rivals,penalize)+.05*w.square().sum()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite objective')
        loss.backward()
        opt.step()
    return w.detach()/scale
