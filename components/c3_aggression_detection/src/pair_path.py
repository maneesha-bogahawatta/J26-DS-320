"""Predict same-pair evolution before scoring physical vs social interaction."""
import numpy as np
from src import dyad_features as df

HORIZONS=(3,5,7)
COLS=[df.NAMES.index(k) for k in ('range','depth_offset','close','hand_gap','raise_max',
      'raise_min','hand_max','hand_min','speed_max','mutual','closing','separating')]


def targets(frames,j,pair):
    # Training only. An unmatched pair is censored rather than filled.
    if j+max(HORIZONS)>=len(frames):
        return None
    seq=frames[j:j+max(HORIZONS)+1]
    if any(pair not in f['pairs'] or f['segment']!=seq[0]['segment'] for f in seq):
        return None
    if any(not .32<=b['t']-a['t']<=.48 for a,b in zip(seq,seq[1:])):
        return None
    return np.concatenate([seq[h]['pairs'][pair][0][COLS] for h in HORIZONS])


def examples(data,keys):
    x,y=[],[]
    for k in keys:
        seq=data[k]['frames']
        for i,f in enumerate(seq):
            for pair,(a,n) in f['pairs'].items():
                if not n:
                    continue
                b=targets(seq,i,pair)
                if b is not None:
                    x.append(a)
                    y.append(b)
    return np.stack(x),np.stack(y)


def basis(x):
    return np.concatenate([x,x*x,np.ones((*x.shape[:-1],1))],axis=-1)


def fit_path(x,y):
    z=basis(x)
    penalty=np.eye(z.shape[1])*3
    penalty[-1,-1]=0
    return np.linalg.solve(z.T@z+penalty,z.T@y)


def predict(x,w):
    return np.clip(basis(x)@w,0,1)


def hold(x):
    return np.tile(x[...,COLS],len(HORIZONS))


def fit(data,keys,w):
    # Equal vote per source and kind. Learn an interaction discriminant
    # on forecasts only, with social actions and quiet pairs as controls.
    by={}
    for k in keys:
        for r in data[k]['rows']:
            by.setdefault((k,r['kind']),[]).append(predict(r['x'],w))
    means={kind:np.mean([np.mean(v,0) for (_,c),v in by.items() if c==kind],0)
           for kind in ('physical','social','quiet')}
    d=means['physical']-.5*(means['social']+means['quiet'])
    return d/max(np.linalg.norm(d),1e-9)


def stream(seq,w,d):
    for frame in seq:
        scores=[(float(predict(x,w)@d),p) for p,(x,n) in frame['pairs'].items() if n]
        yield frame['t'],max(scores,default=(None,None))


def emit(trace,level):
    out=[]
    for t,(s,p) in trace:
        if s is not None and s>level and (not out or t-out[-1]>=5):
            out.append(t)
    return out
