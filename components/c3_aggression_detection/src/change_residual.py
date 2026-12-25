"""Causal semantic innovation with within-source conditional ranking."""
import torch
import torch.nn.functional as F


def series(x,scene,times):
    t=torch.as_tensor(times,dtype=torch.double)
    if len(x)!=len(t) or len(scene)!=len(t) or x.ndim!=2 or len(t)<1:
        raise ValueError('Sequence length')
    if not torch.isfinite(x).all() or not torch.isfinite(t).all() or (t.diff()<=0).any():
        raise ValueError('Invalid series')
    x=F.normalize(x.double())
    s=torch.as_tensor(scene)
    reset=torch.cat([torch.ones(1,dtype=torch.bool),(s[1:]!=s[:-1])|(t.diff()>.6)])
    j=torch.arange(len(t))
    age=j-torch.where(reset,j,0).cummax(0).values
    delta=x-x.roll(1,0)
    # Two observed changes forecast the next change. Only complete histories count.
    context=torch.cat([delta.roll(2,0),delta.roll(1,0)],1)
    valid=age>=3
    return context*valid[:,None],delta*valid[:,None],age


def forecast(normals):
    # Equal total weight per normal recording, including any additional sections.
    groups=[]
    for parts in normals:
        a=torch.cat([x[g>=3] for x,y,g in parts])
        b=torch.cat([y[g>=3] for x,y,g in parts])
        if len(a):
            groups.append(torch.cat([a,b],1)/len(a)**.5)
    if len(groups)<2:
        raise ValueError('Insufficient normals')
    z=torch.cat(groups)
    a,b=z.split([2*z.shape[1]//3,z.shape[1]//3],dim=1)
    gram=a.T@a
    ridge=gram.trace().clamp_min(1e-8)/64
    return torch.linalg.solve(gram+ridge*torch.eye(len(gram),dtype=a.dtype),a.T@b)


def encode(seq,w):
    a,b,age=seq
    err=b if w is None else b-a@w
    # Direction of the unexpected change and its persistence over two steps.
    z=F.normalize(torch.cat([err,err+err.roll(1,0)],1))
    return z*(age>=4)[:,None],age


def learn(pairs,normals,smooth=True):
    if len(pairs)<2 or len(normals)<2:
        raise ValueError('Insufficient ranking groups')
    w=torch.zeros(pairs[0][0].shape[1],dtype=torch.double,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=35,line_search_fn='strong_wolfe')
    # A positive segment must outrank its own earlier high scores and hard normals.
    def closure():
        opt.zero_grad()
        pos=torch.stack([(p@w).mean() for p,q in pairs])
        early=torch.stack([torch.logsumexp(q@w,0)-torch.log(w.new_tensor(len(q))) for p,q in pairs])
        def rival(n):
            if not smooth:
                return (n@w).max()
            return (torch.logsumexp(10*(n@w),0)-torch.log(w.new_tensor(len(n))))/10
        other=torch.stack([rival(n) for n in normals])
        loss=F.softplus(early-pos).mean()+F.softplus(other[:,None]-pos).mean()+.01*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    if smooth and (not torch.isfinite(w).all() or w.norm()<1e-8):
        raise ValueError('Degenerate ranking head')
    return w.detach()


def score(seq,w):
    z,age=seq
    raw=z@w
    if not torch.isfinite(raw).all():
        raise ValueError('Invalid forecast score')
    return torch.where(age>=5,torch.minimum(raw,raw.roll(1)),-torch.inf)
