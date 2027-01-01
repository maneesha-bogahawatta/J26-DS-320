"""Causal person-only feature extraction. No action metadata is accepted."""
import numpy as np
from src import pair_articulation as pa, dyad_model as dm


def descriptor(row,prev,dt):
    if not 0<dt<=.65:
        raise ValueError('Invalid track gap')
    def body(p):
        x=pa.actor(p,1)
        x[:,[0,2,5]]=np.abs(x[:,[0,2,5]])
        return x
    a,b=body(row),body(prev)
    if not np.isfinite(a[:,1:4]).any() or not np.isfinite(b[:,1:4]).any():
        return None
    change=(a-b)*(.4/dt)
    def pool(v):
        return np.r_[np.fmax(*v),np.abs(v[0]-v[1])]
    def center(r):
        return (r[:2]+r[2:4])*.5
    h=row[3]-row[1]
    old=prev[3]-prev[1]
    displacement=np.abs(center(row)-center(prev))*2/(h+old)
    motion=np.r_[displacement,np.log(h/old)]*(.4/dt)
    return np.clip(np.r_[pool(a),pool(change),motion],-1.,1.)


def observe(frames):
    previous=None
    for frame in frames:
        current={}
        if previous and frame['segment']==previous['segment']:
            dt=frame['t']-previous['t']
            if dt<=0:
                raise ValueError('Clock reversal')
            if dt<=.65:
                for i,p in frame['boxes'].items():
                    if i in previous['boxes']:
                        x=descriptor(p,previous['boxes'][i],dt)
                        if x is not None:
                            current[i]=x
        yield frame['t'],current
        previous=frame


def score_stream(observations,model):
    last={}
    trace=[]
    for t,people in observations:
        values={i:dm.score(model['head'],pa.fill(x,model['mean'])) for i,x in people.items()}
        # Two successive observations of the same person must support a warning.
        candidates=[(min(v,last[i]),i) for i,v in values.items() if i in last]
        trace.append((t,{'solo':max(candidates,default=(0.,None))}))
        last=values
    return trace
