"""Opponent-relative pose and change, using only joints observed on the same track."""
import numpy as np

NAMES=('lean','elbow_bend','hand_advance','hand_height','knee_bend','foot_advance','knee_lift')


def actor(row,direction):
    joints=row[5:].reshape(17,3)
    h=float(row[3]-row[1])
    if not np.isfinite(row).all() or h<=0:
        raise ValueError('Invalid person')
    sides=[]
    for side in (0,1):
        a,b,c,d,e,f=joints[5+side::2]
        def rel(p,q,axis):
            if min(p[2],q[2])<.4:
                return np.nan
            return (p[axis]-q[axis])*(direction if axis==0 else -1)/h
        def bend(p,q,r):
            if min(p[2],q[2],r[2])<.4:
                return np.nan
            u,v=p[:2]-q[:2],r[:2]-q[:2]
            x,y=np.linalg.norm(u),np.linalg.norm(v)
            if min(x,y)<.035*h:
                return np.nan
            return .5*(1+np.clip((u@v)/(x*y),-1,1))
        sides.append([rel(a,d,0),bend(a,b,c),rel(c,a,0),rel(c,d,1),
                      bend(d,e,f),rel(f,d,0),rel(e,d,1)])
    return np.clip(sides,-1,1)


def features(now,previous,pair):
    # Pool across sides only after matching anatomical side and track across time.
    a,b=pair
    sign=np.sign(sum(now[b][[0,2]])-sum(now[a][[0,2]]))
    rows=[]
    for i,d in ((a,sign),(b,-sign)):
        x=actor(now[i],d)
        y=actor(previous[i],d)
        both=np.isfinite(x)&np.isfinite(y)
        level=np.fmax(x[0],x[1])
        change=np.where(both,x-y,np.nan)
        peak=np.fmax(change[0],change[1])
        rows.append(np.concatenate([level,peak]))
    # A single actor may have visible evidence, but asymmetry needs both.
    return np.concatenate([np.fmax(*rows),np.abs(rows[0]-rows[1])])


def observations(frames):
    previous=None
    for frame in frames:
        out={}
        if previous and previous['segment']==frame['segment'] and 0<frame['t']-previous['t']<=.65:
            for pair,(x,n) in frame['pairs'].items():
                if n and all(i in previous['boxes'] for i in pair):
                    out[pair]=features(frame['boxes'],previous['boxes'],pair)
        yield out
        previous=frame


def fill(values,reference):
    # Training-only means. Missing components contribute neutral evidence.
    return np.where(np.isfinite(values),values,reference)
