"""Counterfactual visual change learned on pair-tracker blind spots."""
from collections import deque
import numpy as np
from src.dyad_features import Tracker


def unit(x):
    return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))


def directions(views):
    z=unit(views)
    person=z[:,0]-z[:,1]
    shifted=z[:,0]-z[:,2]
    return unit(np.stack((person,shifted,person-shifted),axis=1).mean(0))


class Stream:
    def __init__(self,axes):
        self.axes=axes
        self.tracker=Tracker()
        self.history=deque(maxlen=12)
        self.last=None

    def step(self,t,segment,boxes,rgb):
        if self.last is not None:
            if t<=self.last[0]:
                raise ValueError('Clock regression')
            if t-self.last[0]>.65 or self.last[1]!=segment:
                self.history.clear()
        if rgb.shape!=(512,) or not np.isfinite(rgb).all():
            raise ValueError('Bad RGB feature')
        frame=self.tracker.step(t,segment,boxes)
        missing=not any(n for _,n in frame['pairs'].values())
        z=unit(rgb.astype(float))
        self.last=t,segment
        score=None
        if len(self.history)>=3 and missing:
            # Direction of recent change relative to earlier frames in this shot.
            h=np.stack(self.history)
            delta=(z+h[-1])/2-h[:-1].mean(0)
            score=self.axes@delta/max(.1,np.linalg.norm(delta))
        self.history.append(z)
        return missing,score


def emit(times,scores,level,base=()):
    out=[]
    for t,s in zip(times,scores,strict=True):
        if (t in base or (s is not None and s>level)) and (not out or t-out[-1]>=5-1e-9):
            out.append(t)
    return out
