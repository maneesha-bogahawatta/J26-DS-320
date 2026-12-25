"""Predict future interaction and conditional physical-action evidence on the same dyad."""
import numpy as np
import torch
from src import dyad_features as df

MODES=('two_stage','direct','static')


def train_head(data,keys,positive,negative,width):
    # Balance classes, competing negative types, then recordings. One busy
    # camera should not dominate merely because it produces many pairs.
    xs,ys,ws=[],[],[]
    for label,classes in enumerate((negative,positive)):
        for kind in classes:
            sources=[[r['x'][:width] for r in data[k]['rows'] if r['kind']==kind] for k in keys]
            sources=[np.array(a) for a in sources if len(a)]
            if len(sources)<2:
                raise ValueError('Too few training sources for '+kind)
            for x in sources:
                xs.extend(x)
                ys.extend([label]*len(x))
                ws.extend([.5/(len(classes)*len(sources)*len(x))]*len(x))
    x,y,w=[torch.from_numpy(np.asarray(v,float)) for v in (xs,ys,ws)]
    mean=w@x
    scale=(w@(x-mean).square()).sqrt().clamp_min(.08)
    z=((x-mean)/scale).clamp(-4,4)
    beta=torch.zeros(width+1,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([beta],max_iter=65,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        logits=z@beta[:-1]+beta[-1]
        loss=w@torch.nn.functional.softplus(logits*(1-2*y))+.05*beta[:-1].square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(mean=mean.tolist(),scale=scale.tolist(),beta=beta.detach().tolist(),n=len(ws))


def train(data,keys):
    keys=sorted(keys)
    def head(pos,neg,w=len(df.NAMES)):
        return train_head(data,keys,pos.split(),neg.split(),w)
    return dict(train=keys,columns=df.NAMES,
        engage=head('physical social','quiet other'),
        physical=head('physical','social'),
        direct=head('physical','social other quiet'),
        static=head('physical','social other quiet',len(df.STATIC)))


def score(head,x):
    d=len(head['mean'])
    z=np.clip((x[:d]-head['mean'])/head['scale'],-4.,4.)
    a=z@head['beta'][:-1]+head['beta'][-1]
    return float(1/(1+np.exp(-np.clip(a,-40,40))))


def estimates(model,x):
    a=score(model['engage'],x)
    b=score(model['physical'],x)
    return dict(engage=a,physical=b,two_stage=a*b,direct=score(model['direct'],x),static=score(model['static'],x))


class Scorer:
    """Decisions need two linked samples. Confirm scores without crossing track IDs."""
    def __init__(self,model):
        self.model=model
        self.previous={}

    def update(self,frame):
        best={name:(0.,None) for name in MODES}
        current={}
        for pair,(x,n) in frame['pairs'].items():
            if n<1:
                continue
            scores=estimates(self.model,x)
            current[pair]=scores
            for mode in MODES:
                # Causal two-sample smoother, half weight at initialization.
                strength=.5*(scores[mode]+self.previous.get(pair,{}).get(mode,0.))
                if strength>best[mode][0]:
                    best[mode]=(strength,pair)
        self.previous=current
        return best


def trace(frames,model):
    policy=Scorer(model)
    return [(f['t'],policy.update(f)) for f in frames]


def emit(rows,mode,level):
    accepted=[]
    for t,result in rows:
        score,pair=result[mode]
        if score>level and pair is not None and (not accepted or t-accepted[-1]>=5.-1e-9):
            accepted.append(t)
    return accepted


def calibrate(bank,mode,ids,labels):
    # Smallest strict cutoff excluding every control. If a larger cutoff improves
    # development timing, prefer it. Never read labels outside designated IDs.
    controls=[k for k in ids if labels[k] is None]
    events=[k for k in ids if labels[k] is not None]
    if not controls or not events:
        raise ValueError('Need events and controls')
    low=max(v[mode][0] for k in controls for _,v in bank[k])
    levels={low}|{v[mode][0] for k in events for _,v in bank[k] if v[mode][0]>low}
    candidates=[]
    for level in levels:
        leads=[labels[k]-w[0] for k in events if (w:=emit(bank[k],mode,level))]
        hit=sum(1<=s<=3 for s in leads)
        robust=sum(1.2<=s<=3 for s in leads)
        candidates.append((hit,robust,-len(leads) if hit else 0,-level))
    hits,safe,_,neg=max(candidates)
    return dict(level=-neg,minimum=low,timely=hits,robust=safe)
