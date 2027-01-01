"""Current detection as a spatial query over preceding camera-compensated fields."""
from collections import deque
import numpy as np
from src import field_cache as fc

MODES=('relative','person','shifted')


def query(boxes,wh):
    chosen=fc.view.people(boxes)
    if not chosen:
        return None
    b=np.asarray(chosen)[:,:4]*(np.tile(fc.SIZE,2)/np.tile(wh,2))
    h=max(16.,float(max(b[:,3]-b[:,1])))
    center=((b[:,:2]+b[:,2:])/2).mean(0)
    width=max(h,1.2*np.ptp(b[:,[0,2]]))
    xy=(fc.POINTS-center)/[width,h]
    idx=np.nonzero((abs(xy[:,:,0])<=.6)&(abs(xy[:,:,1])<=.7))
    if len(idx[0])<4:
        return None
    return idx,xy[idx],h


def dynamics(v,xy,h):
    # Remove common translation. Velocities are in approximate box heights/s.
    raw=v/h
    centered=raw-raw.mean(1,keepdims=True)
    motion=np.linalg.norm(centered,axis=2)
    top=xy[:,1]<.1
    arm=motion[:,top].mean(1) if top.any() else motion.mean(1)
    radial=(centered*xy).sum(2)/np.maximum(.15,np.linalg.norm(xy,axis=1))
    closing=np.maximum(0,-radial).mean(1)
    opening=np.maximum(0,radial).mean(1)
    mean=motion.mean(1)
    peaks=motion.max(1)
    turn=np.linalg.norm(centered[-1]-centered[:-1].mean(0),axis=1).mean()
    vars=np.log1p(np.stack([mean,peaks,arm,closing,opening],1))
    return np.r_[vars[-1],vars[-1]-vars[:-1].mean(0),np.log1p(turn)]


class State:
    def __init__(self):
        self.history=deque(maxlen=4)

    def step(self,t,scene,field,valid,boxes,wh):
        if self.history:
            prev,seg,_=self.history[-1]
            if t<=prev:
                raise ValueError('Time order')
            if scene!=seg or t-prev>.65:
                self.history.clear()
        if not valid:
            self.history.clear()
            return None
        if field.shape!=fc.POINTS.shape or not np.isfinite(field).all():
            raise ValueError('Bad flow')
        self.history.append((t,scene,field.copy()))
        if len(self.history)<2:
            return None
        q=query(boxes,wh)
        if q is None:
            return None
        (y,x),xy,h=q
        past=np.stack([z for _,_,z in self.history])
        person=dynamics(past[:,y,x],xy,h)
        shifted=dynamics(past[:,y,(x+16)%32],xy,h)
        return dict(person=person,shifted=shifted,relative=person-shifted)


def extract(pose,flow,times):
    n=len(times)
    if (len(flow['idx'])!=n or not np.array_equal(pose['idx'][:n],flow['idx'])
            or not np.allclose(times,pose['times'][:n],rtol=0,atol=1e-7)
            or str(pose['digest'])!=str(flow['digest']) or str(pose['weights'])!=fc.view.det.SHA):
        raise ValueError('Unaligned caches')
    scene=flow['flow_scene'] if 'flow_scene' in flow else flow['segment']
    wh,off,obs=pose['wh'],pose['offsets'],pose['observed']
    state=State()
    used=[]
    data={name:[] for name in MODES}
    for i,(t,c,s,v,ok) in enumerate(zip(times,pose['segment'][:n],scene,flow['v'],flow['valid'],strict=True)):
        result=state.step(t,(int(c),int(s)),v,ok,obs[off[i]:off[i+1]],wh)
        if result is not None:
            used.append(t)
            for name in MODES:
                data[name].append(result[name])
    return used,{name:np.asarray(x,dtype=float).reshape(-1,11) for name,x in data.items()}
