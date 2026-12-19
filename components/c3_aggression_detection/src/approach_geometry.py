"""Causal visual approach cues from observed boxes, in image coordinates."""
from dataclasses import dataclass
from itertools import combinations
from collections import deque

import numpy as np

COLUMNS = ('person','pair','continued','linked_pair','loom','ttc','urgent','speed',
           'raised','pair_raised','near','approach','interaction','lateral','separation')


@dataclass(frozen=True)
class Person:
    xy: np.ndarray
    h: float
    conf: float
    raised: float


def people(rows):
    result = []
    for row in rows:
        x,y,u,v,p = row[:5]
        h = v-y
        if h<12 or u-x<3 or p<.16:
            continue
        joints = row[5:].reshape(17,3)
        wrist = []
        for a,b in ((5,9),(6,10)):
            if min(joints[a,2],joints[b,2])>=.4:
                wrist.append(np.clip(.5+(joints[a,1]-joints[b,1])/h*3,0.,1.))
        result.append(Person(np.array([(x+u)/2,(y+v)/2]),float(h),float(p),max(wrist,default=0.)))
    return result


def association(old,new):
    """Require an unambiguous mutual match. Never interpolate missing boxes."""
    if not old or not new:
        return {}
    cost = np.array([[np.linalg.norm(a.xy-b.xy)/np.sqrt(a.h*b.h)+.5*abs(np.log(a.h/b.h))
                      if .52<a.h/b.h<1.93 else 9. for b in new] for a in old])
    links = {}
    for i,j in enumerate(cost.argmin(1)):
        d = cost[i,j]
        if d>.8 or i!=cost[:,j].argmin():
            continue
        if sum(cost[i,:]<d+.08)>1 or sum(cost[:,j]<d+.08)>1:
            continue
        links[j] = i
    return links


def distance(a,b):
    # Centre separation in mean body heights reduces sensitivity to global zoom.
    return 2*(a.xy-b.xy)/(a.h+b.h)


def entering(delta,velocity,radius=.42):
    """First crossing of an image-plane proximity circle at constant velocity."""
    r = float(delta@delta-radius*radius)
    if r<=0:
        return 0.
    approach = float(-delta@velocity)
    speed = float(velocity@velocity)
    disc = approach*approach-speed*r
    if approach<=0 or speed<1e-8 or disc<0:
        return np.inf
    return r/(approach+np.sqrt(disc))


def kernel(t):
    return max(0.,1.-abs(t-1.8)/1.8)


def pair_values(a,b,history):
    d = distance(a,b)
    sep = np.linalg.norm(d)
    raised = max(a.raised,b.raised)
    quality = np.sqrt(a.conf*b.conf)
    near = np.exp(-max(0.,sep-.35))
    score = dict(pair=1.,near=near*quality,pair_raised=near*raised*quality)
    if not history:
        return score
    velocities = [(d-past)/elapsed for past,elapsed in history]
    v = np.median(velocities,axis=0)
    t = entering(d,v)
    closing = max(0.,-d@v/max(.1,sep))
    crossing = abs(d[0]*v[1]-d[1]*v[0])/max(.1,sep)
    score.update(linked_pair=1.,ttc=kernel(t)*quality,
                 urgent=quality*(0<t<1.),approach=min(1.,closing)*quality,
                 interaction=kernel(t)*quality*(.5+.5*raised),
                 lateral=min(1.,crossing)*quality,separation=min(1.,sep/3.)*quality)
    return score


class Geometry:
    def __init__(self):
        self.frames = deque(maxlen=4)
        self.serial = 0

    def step(self,t,segment,rows):
        if not np.isfinite(t) or not np.isfinite(rows).all():
            raise ValueError('Bad observation')
        obs = people(rows)
        if self.frames:
            last,prev,_ = self.frames[-1]
            if t<=last:
                raise ValueError('Nonincreasing clock')
            if segment!=prev or t-last>.65:
                self.frames.clear()
        previous = self.frames[-1][2] if self.frames else {}
        prev_keys = list(previous)
        links = association(list(previous.values()),obs)
        current = {}
        for j,item in enumerate(obs):
            if j in links:
                key = prev_keys[links[j]]
            else:
                self.serial+=1
                key = self.serial
            current[key] = item
        result = dict.fromkeys(COLUMNS,0.)
        for k,a in current.items():
            result['person'] = 1.
            result['raised'] = max(result['raised'],a.raised*a.conf)
            past = [(frame[k],t-old) for old,_,frame in self.frames if k in frame]
            if not past:
                continue
            result['continued'] = 1.
            # A positive fractional scale rate can reflect approach to the camera
            # or camera zoom. Treat it as a cue, never as measured human contact.
            growth = np.median([(a.h/p.h-1.)/dt for p,dt in past])
            speed = np.median([np.linalg.norm(a.xy-p.xy)/a.h/dt for p,dt in past])
            if growth>0:
                result['loom'] = max(result['loom'],kernel(1./growth)*a.conf)
            result['speed'] = max(result['speed'],min(1.,speed)*a.conf)
        for i,j in combinations(current,2):
            history = [(distance(f[i],f[j]),t-u) for u,_,f in self.frames if i in f and j in f]
            values = pair_values(current[i],current[j],history)
            for k,v in values.items():
                result[k] = max(result[k],v)
        self.frames.append((t,segment,current))
        return np.array(list(result.values()),dtype=float)


def trace(z):
    tracker = Geometry()
    obs = z['observed']
    times,offsets,segments = z['times'],z['offsets'],z['segment']
    if (len(offsets)!=len(times)+1 or offsets[0]!=0 or offsets[-1]!=len(obs)
            or np.any(np.diff(offsets)<0) or obs.shape[1]!=56):
        raise ValueError('Bad detection cache')
    return np.stack([tracker.step(float(t),int(segment),obs[a:b])
                     for t,segment,a,b in zip(times,segments,offsets[:-1],offsets[1:],strict=True)])
