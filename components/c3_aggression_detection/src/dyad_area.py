"""Causal two-person path signatures on continuous observed joint channels."""
from collections import deque
import numpy as np

MODES=('unordered','ordered')


def pose(row,sign):
    j=row[5:].reshape(17,3)
    h=row[3]-row[1]
    if h<=0 or not np.isfinite(row).all():
        raise ValueError('Pose')
    # Two sides stay separate until after integrating a path.
    block=[]
    for side in (0,1):
        shoulder,_,hand,hip,_,foot=j[5+side::2]
        def delta(a,b,i):
            if min(a[2],b[2])<.4:
                return np.nan
            return np.clip((a[i]-b[i])*(sign if i==0 else -1)/h,-1,1)
        block.extend([delta(shoulder,hip,0),delta(hand,shoulder,0),
                      delta(hand,hip,1),delta(foot,hip,0)])
    return np.asarray(block)


def pool(x,axes):
    ok=np.isfinite(x)
    return np.where(ok,x,0).sum(axis=axes)/np.maximum(1,ok.sum(axis=axes))


def signature(path):
    # Index by time, actor, anatomical side and channel.
    if not 3<=len(path)<=5 or path.shape[1:]!=(2,8):
        raise ValueError('History')
    p=path.reshape(len(path),2,2,4)
    steps=np.diff(p,axis=0)
    change=p[-1]-p[0]
    travel=np.abs(steps).sum(0)
    change=np.where(np.isfinite(travel),change,np.nan)
    base=np.r_[pool(change,(0,1)),pool(abs(change),(0,1)),pool(travel,(0,1))]
    u,v=(p[:-1]-p[0])[:,0].reshape(-1,8),(p[:-1]-p[0])[:,1].reshape(-1,8)
    a,b=steps[:,0].reshape(-1,8),steps[:,1].reshape(-1,8)
    # Twice signed area of the closed path. Reversing time flips its sign.
    area=(u.T@b-a.T@v).reshape(2,4,2,4)
    # Exchange partners: A becomes -A.T. Pool without ordering IDs.
    signed=pool(area,(0,2))
    mag=pool(abs(area),(0,2))
    return base, np.r_[10*(signed-signed.T)[np.triu_indices(4,1)]/2,
                       10*(mag+mag.T)[np.triu_indices(4)]/2]


class Paths:
    def __init__(self):
        self.last=None
        self.buf={}

    def step(self,frame):
        t,s=frame['t'],frame['segment']
        if not np.isfinite(t) or self.last and t<=self.last[0]:
            raise ValueError('Clock')
        if self.last and (s!=self.last[1] or t-self.last[0]>.65):
            self.buf.clear()
        self.last=t,s
        current={}
        out={}
        for pair,(x,n) in frame['pairs'].items():
            a,b=[frame['boxes'][k] for k in pair]
            sign=np.sign(a[0]*-1-a[2]+b[0]+b[2])
            if not sign:
                continue
            q=self.buf.get(pair)
            if not n or not q or q[-1][0]!=sign:
                q=deque(maxlen=5)
            q.append((sign,np.stack([pose(a,sign),pose(b,-sign)])))
            current[pair]=q
            if len(q)<3:
                continue
            p=np.stack([z for _,z in q])
            if not np.isfinite(p).all(0).any(1).all():
                continue
            base,area=signature(p)
            out[pair]=dict(unordered=np.r_[x,base],ordered=np.r_[x,base,area])
        self.buf=current
        return out


def extract(frames):
    state=Paths()
    return [state.step(f) for f in frames]
