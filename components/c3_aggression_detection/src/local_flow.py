"""Camera-relative motion from sparse, backward-only image tracks inside human boxes."""
from pathlib import Path
import time
import cv2
import numpy as np

from src import approach_inputs as det
from src.foundation_io import write_json,sha256

OUT = Path('outputs/local_flow_20261219')
FIELDS = ('support','speed','spread','arm_residual','expansion','direction_change',
          'upper_peak','human_contrast','second_speed','opposing')
SIZE = (352,198)


def gray(frame):
    return cv2.cvtColor(cv2.resize(frame,SIZE,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)


def points(now,old):
    p = cv2.goodFeaturesToTrack(now,maxCorners=700,qualityLevel=.004,minDistance=3,blockSize=3)
    if p is None or len(p)<15:
        return None
    opts = dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,12,.02))
    q,ok,err = cv2.calcOpticalFlowPyrLK(now,old,p,None,**opts)
    back,valid,_ = cv2.calcOpticalFlowPyrLK(old,now,q,None,**opts)
    mask = ((valid.ravel()>0)&(ok.ravel()>0)&(err.ravel()<24)&
            (np.linalg.norm((back-p).reshape(-1,2),axis=1)<1.2))
    return p[mask,0,:],q[mask,0,:]


def subtract_camera(p,q,bg):
    if bg.sum()<12:
        return None
    m,inliers=cv2.estimateAffinePartial2D(q[bg],p[bg],method=cv2.RANSAC,
                       ransacReprojThreshold=1.5,maxIters=100,confidence=.99,refineIters=5)
    if m is None or inliers.sum()<max(10,.5*bg.sum()):
        return None
    return p-(q@m[:,:2].T+m[:,2])


def measure(now,old,boxes,wh,dt):
    empty=np.zeros(len(FIELDS))
    if dt<=0 or dt>.25 or not len(boxes):
        return empty
    tracks=points(now,old)
    if tracks is None:
        return empty
    p,q=tracks
    rects=boxes[boxes[:,4]>=.16,:4]*np.tile(np.array(SIZE)/np.asarray(wh),2)
    if len(p)<15 or len(rects)==0:
        return empty
    inside=((p[None,:,:]>=rects[:,None,:2])&(p[None,:,:]<rects[:,None,2:])).all(-1)
    bg=~inside.any(0)
    velocity=subtract_camera(p,q,bg)
    if velocity is None:
        return empty
    noise=np.median(np.linalg.norm(velocity[bg],axis=1))
    people=[]
    for box,mask in zip(rects,inside):
        h=box[3]-box[1]
        if mask.sum()<5 or h<10:
            continue
        z=p[mask]
        v=velocity[mask]
        center=np.median(v,axis=0)
        speed=np.linalg.norm(center)
        deviation=np.linalg.norm(v-center,axis=1)
        rate=h*dt
        r=(z-(box[:2]+box[2:])/2)/h
        upper=r[:,1]<.10
        lower=r[:,1]>=.10
        arm=0.
        if upper.sum()>=2 and lower.sum()>=2:
            arm=np.linalg.norm(np.median(v[upper],0)-np.median(v[lower],0))/rate
        residual=np.quantile(deviation,.8)
        expansion=np.sum(r*(v-center),axis=1)/np.maximum(.02,np.sum(r*r,axis=1))
        features=[1.,speed/rate,residual/rate,arm,max(0.,np.median(expansion)/rate),
                  max(0.,np.mean(np.linalg.norm(v,axis=1))-speed)/rate,
                  np.quantile(deviation[upper],.9)/rate if upper.any() else 0.,
                  max(0.,speed+residual-2*noise)/rate]
        people.append((features,center/rate))
    if not people:
        return empty
    values,directions=zip(*people)
    agg=np.max(values,axis=0)
    speeds=sorted([v[1] for v in values],reverse=True)
    opposed=max((np.linalg.norm(a-b) for i,a in enumerate(directions) for b in directions[:i]),default=0.)
    return np.clip(np.r_[agg,speeds[1] if len(speeds)>1 else 0.,opposed],0.,2.)


def extract(r,z):
    path=Path(r['video'])
    if sha256(path)!=r['digest'] or str(z['digest'])!=r['digest']:
        raise ValueError('Source drift')
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps=cap.get(5)
        current=det.sf.frame_numbers(r['times'],fps)
        if not np.array_equal(current,z['idx']):
            raise ValueError('Index drift')
        lag=max(1,round(fps*.12))
        obs,offsets,segments=z['observed'],z['offsets'],z['segment']
        values=[]
        pointer=0
        for i,end in enumerate(current):
            if i==0 or segments[i]!=segments[i-1] or offsets[i]==offsets[i+1]:
                values.append(np.zeros(len(FIELDS)))
                continue
            start=end-lag
            if start<current[i-1] or start<pointer:
                raise ValueError('Unsupported sample clock')
            frames=[]
            for target in [start,end]:
                while pointer<target:
                    if not cap.grab():
                        raise ValueError('Truncated video')
                    pointer+=1
                ok,image=cap.read()
                if not ok:
                    raise ValueError('Decode failed')
                pointer+=1
                frames.append(gray(image))
            values.append(measure(frames[1],frames[0],obs[offsets[i]:offsets[i+1]],z['wh'],lag/fps))
        return np.stack(values)
    finally:
        cap.release()


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    rows=det.raw.read(det.OUT/'sources.json')['sources']
    hashes=det.raw.read(det.OUT/'hashes.json')
    write_json(OUT/'plan.json',dict(script=sha256(__file__),fields=FIELDS,inputs=hashes,
                                   manifest=sha256(det.OUT/'sources.json')))
    start=time.monotonic()
    receipts={}
    for i,r in enumerate(rows):
        k=r['key']
        source=det.OUT/(k+'.npz')
        if sha256(source)!=hashes[k]:
            raise ValueError('Detection cache drift')
        p=OUT/(k+'.npz')
        if not p.exists():
            with np.load(source,allow_pickle=False) as z:
                x=extract(r,z)
            with p.with_suffix('.tmp').open('wb') as file:
                np.savez(file,features=x,times=r['times'],source=hashes[k])
            p.with_suffix('.tmp').replace(p)
        receipts[k]=sha256(p)
        if (i+1)%10==0 or i+1==len(rows):
            print(i+1,round(time.monotonic()-start,2),flush=True)
    write_json(OUT/'hashes.json',receipts)


if __name__=='__main__':
    run()
