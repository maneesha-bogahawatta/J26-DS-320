"""Learn within-recording timing from bags of observed, sustained person pairs."""
import numpy as np
import torch
from src import dyad_features as dyad

# About one second of matching at 2.5 decisions/s. No missing joint interpolation.
NAMES=('range','close','raise_max','raise_min','hand_max','hand_min','hand_gap',
       'closing','separating','lateral','parallel','mutual','speed_max','speed_min',
       'projection','miss_distance','time_to_proximity','growth','stopping','acceleration','wrist_change')
INDEX=[dyad.NAMES.index(k) for k in NAMES]
WIDTH=2*len(INDEX)


class Stream:
    def __init__(self):
        self.tracker=dyad.Tracker()
        self.previous={}

    def step(self,t,scene,rows):
        current=self.tracker.step(t,scene,rows)['pairs']
        candidates=[]
        now={}
        for pair,(feats,history) in current.items():
            features=feats[INDEX]
            now[pair]=features
            if history and pair in self.previous:
                old=self.previous[pair]
                candidates.append(np.r_[features,features-old])
        self.previous=now
        return np.asarray(candidates,dtype=float).reshape(-1,WIDTH)


def sequence(z):
    state=Stream()
    off=z['offsets']
    rows=z['observed']
    if len(off)!=len(z['times'])+1 or off[0]!=0 or off[-1]!=len(rows) or np.any(np.diff(off)<0):
        raise ValueError('Bad offsets')
    return [(float(t),state.step(float(t),int(c),rows[a:b]))
            for t,c,a,b in zip(z['times'],z['segment'],off[:-1],off[1:],strict=True)]


def bag(seq,start,end):
    items=[v for t,v in seq if start<=t<end and len(v)]
    return np.concatenate(items) if items else np.empty((0,WIDTH))


def grouped(seq,episodes):
    groups=[]
    for start,contact in episodes:
        # Model a lead of [1,3] after 200 ms processing delay. Source time only.
        positive=bag([(t,x) for t,x in seq if 1.2<=contact-t<=3.2],start,contact)
        negative=bag([(t,x) for t,x in seq if contact-t>3.2],start,contact)
        if len(positive):
            groups.append((positive,negative))
    return groups


def train(positive,normal):
    # Each video gets equal weight, then each usable event. A smooth maximum
    # lets the responsible pair and tick be latent, not manually selected.
    positive={k:v for k,v in positive.items() if v}
    normal={k:v for k,v in normal.items() if len(v)}
    if len(positive)<2 or len(normal)<2 or set(positive)&set(normal):
        raise ValueError('Invalid supervision')
    reference=[np.concatenate([a for a,b in episodes]) for episodes in positive.values()]+list(normal.values())
    mean=np.mean([x.mean(0) for x in reference],0)
    scale=np.maximum(.08,np.sqrt(np.mean([((x-mean)**2).mean(0) for x in reference],0)))
    def tensor(x):
        return torch.from_numpy(np.clip((x-mean)/scale,-4,4)).double()
    pos=[[(tensor(a),tensor(b)) for a,b in episodes] for episodes in positive.values()]
    neg=[tensor(x) for x in normal.values()]
    w=torch.zeros(WIDTH,dtype=torch.double,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.025)
    def peak(x):
        scores=x@w
        return (torch.softmax(scores*3,dim=0)*scores).sum()
    for _ in range(80):
        opt.zero_grad()
        background=torch.stack([peak(x) for x in neg])
        losses=[]
        for episodes in pos:
            loss=[]
            for a,b in episodes:
                score=peak(a)
                relative=torch.nn.functional.softplus(background-score).mean()
                if len(b):
                    relative=.5*(relative+torch.nn.functional.softplus(peak(b)-score))
                loss.append(relative)
            losses.append(torch.stack(loss).mean())
        cost=torch.stack(losses).mean()+.15*w.square().sum()
        cost.backward()
        opt.step()
    return dict(used={k:len(v) for k,v in positive.items()},normal=list(normal),
                mean=mean.tolist(),scale=scale.tolist(),weight=w.detach().tolist())


def score(model,x):
    if not len(x):
        return None
    return float(np.max(np.clip((x-model['mean'])/model['scale'],-4,4)@model['weight']))


def alarms(seq,model):
    hits=[]
    for t,x in seq:
        value=score(model,x)
        if value is not None and value>model['level'] and (not hits or t-hits[-1]>=5-1e-9):
            hits.append(t)
    return hits
