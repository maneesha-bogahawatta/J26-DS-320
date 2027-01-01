"""Train visual change detectors using scene-balanced optimal transport."""
import torch
from torch.nn import functional as F
from src import transition_rescue as tr

MODES=('uniform','transport','grounded')


def transport(q,k,temperature=.04):
    # Entropic transport with equal positive and normal source marginals.
    if temperature<=0 or min(len(q),len(k))<2 or not torch.isfinite(torch.cat([q,k])).all():
        raise ValueError('Invalid transport inputs')
    logits=F.normalize(q)@F.normalize(k).T/temperature
    a=logits.new_zeros(len(q))
    b=logits.new_zeros(len(k))
    for _ in range(200):
        a=-torch.logsumexp(logits+b[None,:],dim=1)
        b=logits.new_tensor(len(q)/len(k)).log()-torch.logsumexp(logits+a[:,None],dim=0)
    w=(a[:,None]+logits+b[None,:]).exp()
    # Near-permutation solutions can converge slowly. Cap the two marginals,
    # then distribute the small residual using their outer product.
    if not torch.isfinite(w).all() or (w.sum(1)-1).abs().max()>.02:
        raise ValueError('Unstable transport')
    w=w/w.sum(1,keepdim=True).clamp_min(1)
    target=len(q)/len(k)
    w=w*(target/w.sum(0).clamp_min(target))
    r=(1-w.sum(1)).clamp_min(0)
    c=(target-w.sum(0)).clamp_min(0)
    w=w+torch.outer(r,c)/r.sum().clamp_min(1e-12)
    if max(float((w.sum(1)-1).abs().max()),float((w.sum(0)-len(q)/len(k)).abs().max()))>1e-5:
        raise ValueError('Transport did not converge')
    return w


def example(x,t,scene,boundary=None,caption=None):
    if boundary is not None and (max(t)>=boundary or caption is None):
        raise ValueError('Future frame or absent caption')
    raw=F.normalize(x.double())
    z,ok,reset=tr.features(raw,scene,t)
    if not ok.any():
        return None
    if boundary is None:
        return dict(context=raw.mean(0),normal=z[ok])
    lead=boundary-torch.as_tensor(t,dtype=torch.double)
    target=ok&(lead>=1)&(lead<=3)
    if not target.any():
        return None
    attention=torch.softmax((raw[target]@caption.double())/.04,0)
    prior=ok&(lead>4)
    return dict(context=raw[lead>=1].mean(0),uniform=z[target].mean(0),
                grounded=attention@z[target],earlier=z[prior])


def train(pos,normal,mode):
    if mode not in MODES or len(pos)<3 or len(normal)<3:
        raise ValueError('Invalid training groups')
    p=torch.stack([r['grounded' if mode=='grounded' else 'uniform'] for r in pos])
    if mode=='uniform':
        mass=p.new_full((len(p),len(normal)),1/len(normal))
    else:
        mass=transport(torch.stack([r['context'] for r in pos]),torch.stack([r['context'] for r in normal]))
    # Select one challenging window per source for each positive. Keep scene
    # balancing separate from temporal match strength within a source.
    rivals=[]
    for v in normal:
        n=v['normal']
        rivals.append(n[(p@n.T).argmax(1)])
    controls=(mass[:,:,None]*torch.stack(rivals,1)).sum(1)
    for i,r in enumerate(pos):
        early=r['earlier']
        if len(early):
            controls[i]=.5*(controls[i]+early[(early@p[i]).argmax()])
    diff=p-controls
    w=diff.T@torch.linalg.solve(diff@diff.T+torch.eye(len(diff),dtype=p.dtype),p.new_ones(len(diff)))
    if not torch.isfinite(w).all() or w.norm()<1e-8:
        raise ValueError('Collapsed model')
    return w,mass


def infer(x,t,scene,w):
    return tr.scores(tr.features(x,scene,t),w)
