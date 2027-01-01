"""Single-reference deletion sensitivity of a top-three retrieval margin."""
from collections import deque
import math
import torch
from torch.nn.functional import normalize
from src.teacher_replay import relative


def margins(query,positive,negative):
    # One prototype per source. Removing a negative cannot reduce the margin.
    if len(positive)<4 or len(negative)<3:
        raise ValueError('Insufficient prototypes')
    pos=(query@positive.T).topk(4,dim=1).values
    neg=(query@negative.T).topk(3,dim=1).values.mean(1)
    return pos[:,:3].mean(1)-neg,pos[:,1:].mean(1)-neg


class Guard:
    def __init__(self,refs):
        self.pos=refs['positive']
        self.neg=refs['negative']
        self.window=deque(maxlen=8)
        self.previous=None
        self.pending=False
        self.last=-math.inf

    def step(self,t,scene,feature,appearance,proposal):
        if not math.isfinite(t) or not math.isfinite(appearance) or not torch.isfinite(feature).all():
            raise ValueError('Invalid observation')
        if self.previous:
            u,s=self.previous
            if t<=u:
                raise ValueError('Time regression')
            if s!=scene or t-u>.5:
                self.pending=False
            if s!=scene or t-u>1:
                self.window.clear()
        self.window.append(feature.double())
        self.previous=t,scene
        query=relative(normalize(torch.stack(list(self.window))))[-1:]
        original,bound=[float(a.item()) for a in margins(query,self.pos,self.neg)]
        approved=bound>0 and (proposal or (self.pending and appearance>.5))
        self.pending=bool(proposal and bound<=0)
        alarm=approved and t-self.last>=5-1e-9
        if alarm:
            self.last=t
        return original,bound,alarm
