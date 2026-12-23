"""One bounded, past-only interaction history per pair of mutually matched tracks."""
from itertools import combinations
from collections import deque
import numpy as np
from src import approach_geometry as geo

STATIC=('range','depth_offset','size_difference','overlap_x','overlap_y','close','very_close',
        'raise_max','raise_min','toward_max','toward_min','hand_max','hand_min','hand_gap',
        'stance_max','stance_min')
HISTORY=('closing','separating','lateral','parallel','mutual','speed_max','speed_min','projection',
         'miss_distance','time_to_proximity','growth','stopping','acceleration','wrist_change')
NAMES=STATIC+HISTORY


def eligible(rows):
    if rows.ndim!=2 or rows.shape[1]!=56 or not np.isfinite(rows).all():
        raise ValueError('Invalid detection array')
    return rows[(rows[:,4]>=.16)&(rows[:,3]-rows[:,1]>=12)&(rows[:,2]-rows[:,0]>=3)]


def posture(row,direction):
    j=row[5:].reshape(17,3)
    h=row[3]-row[1]
    def mid(a,b):
        if min(j[a,2],j[b,2])<.4:
            return None
        return (j[a,:2]+j[b,:2])/2
    ears=mid(3,4)
    eyes=mid(1,2)
    ref=ears if ears is not None else eyes
    face=0.
    if ref is not None and j[0,2]>.4:
        face=np.clip((j[0,0]-ref[0])*direction*25/h,-1.,1.)
    hands=[j[u,:2] for u in (9,10) if j[u,2]>.4]
    reach=max([0.]+[(q[0]-(row[0]+row[2])/2)*direction/h for q in hands])
    stance=abs(j[16,0]-j[15,0])/h if min(j[16,2],j[15,2])>.4 else 0.
    return face,min(1.,reach),min(1.,stance),hands


def features(a,b,p,q,history):
    # Reversing the order of a pair must not change its risk.
    d=geo.distance(a,b)
    sep=float(np.linalg.norm(d))
    axis=d/max(1e-6,sep)
    size=(a.h+b.h)/2
    facing=np.sign(b.xy[0]-a.xy[0])
    f,r,s,hands=posture(p,facing)
    g,u,z,other=posture(q,-facing)
    gap=min([1.]+[np.linalg.norm(l-m)/size for l in hands for m in other])
    overlap=np.maximum(0.,np.minimum(p[2:4],q[2:4])-np.maximum(p[:2],q[:2]))/size
    static=[min(sep/4,1.),min(abs(p[3]-q[3])/size,1.),min(abs(np.log(a.h/b.h)),1.),
            *overlap,np.exp(-sep),np.exp(-sep*3),max(a.raised,b.raised),min(a.raised,b.raised),
            max(f,g),min(f,g),max(r,u),min(r,u),1-gap,max(s,z),min(s,z)]
    if not history:
        return np.array(static+[0.]*len(HISTORY))
    va,vb,v,scale,wrist=[],[],[],[],[]
    for dt,old_a,old_b in history:
        va.append((a.xy-old_a.xy)/(dt*(old_a.h+a.h)*.5))
        vb.append((b.xy-old_b.xy)/(dt*(old_b.h+b.h)*.5))
        v.append((d-geo.distance(old_a,old_b))/dt)
        scale.append(np.log(size/((old_a.h+old_b.h)*.5))/dt)
        wrist.append((max(a.raised,b.raised)-max(old_a.raised,old_b.raised))/dt)
    va,vb=np.median(va,axis=0),np.median(vb,axis=0)
    speed1,speed2=np.linalg.norm(va),np.linalg.norm(vb)
    velocity=np.median(v,axis=0)
    closing=-velocity@axis
    miss=np.linalg.norm(d+velocity*np.clip(-d@velocity/max(velocity@velocity,1e-5),0.,3.))
    accel=0. if len(v)==1 else -(v[-1]-v[0])@axis
    moving=[max(0.,closing),max(0.,-closing),abs(velocity[0]*axis[1]-velocity[1]*axis[0]),
            va@vb/max(.05,speed1*speed2),max(0.,min(-va@axis,vb@axis)),max(speed1,speed2),
            min(speed1,speed2),np.exp(-np.linalg.norm(d+1.8*velocity)),np.exp(-miss),
            geo.kernel(geo.entering(d,velocity)),np.median(scale),max(0.,-accel),max(0.,accel),np.median(wrist)]
    return np.clip(static+moving,-1.,1.)


class Tracker:
    def __init__(self):
        self.previous=deque(maxlen=4)
        self.serial=0

    def step(self,t,segment,rows):
        if not np.isfinite(t) or (self.previous and t<=self.previous[-1][0]):
            raise ValueError('Invalid time')
        if self.previous and (t-self.previous[-1][0]>.65 or self.previous[-1][1]!=segment):
            self.previous.clear()
        filtered=eligible(rows)
        people=geo.people(filtered)
        old=self.previous[-1][2] if self.previous else {}
        links=geo.association(list(old.values()),people)
        now,boxes={},{}
        for i,x in enumerate(people):
            if i in links:
                key=list(old)[links[i]]
            else:
                self.serial+=1
                key=self.serial
            now[key]=x
            boxes[key]=filtered[i]
        pairs={}
        for i,j in combinations(sorted(now),2):
            a,b=now[i],now[j]
            if max(a.h,b.h)>2.5*min(a.h,b.h) or np.linalg.norm(geo.distance(a,b))>4.:
                continue
            history=[(t-u,p[i],p[j]) for u,_,p in self.previous if i in p and j in p]
            pairs[i,j]=(features(a,b,boxes[i],boxes[j],history),len(history))
        self.previous.append((t,segment,now))
        return dict(t=t,segment=segment,boxes=boxes,pairs=pairs)


def sequence(z):
    tr=Tracker()
    off,obs=z['offsets'],z['observed']
    if len(off)!=len(z['times'])+1 or off[0]!=0 or off[-1]!=len(obs) or np.any(np.diff(off)<0):
        raise ValueError('Invalid offsets')
    return [tr.step(float(t),int(c),obs[a:b]) for t,c,a,b in
            zip(z['times'],z['segment'],off[:-1],off[1:],strict=True)]
