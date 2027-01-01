"""Offline, provisional training proposals only. Never import this module into inference."""
from pathlib import Path
from zipfile import ZipFile
import cv2
import torch
import numpy as np
from src import participant_fit as fit, bout_cache
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.foundation_io import sha256,write_json

OUT=Path('outputs/backward_regions_v1')
boxes=fit.ref.boxes


def seed_points(gray,box):
    x,y,w,h=box
    mask=np.zeros_like(gray)
    mask[max(0,y+h//10):y+h-h//10,max(0,x+w//10):x+w-w//10]=255
    return cv2.goodFeaturesToTrack(gray,60,.01,3,mask=mask)


def walk(frames,scenes,seed,box,requested):
    """Retain original features only. No re-seeding into another region."""
    pts=seed_points(frames[seed],box)
    if pts is None or len(pts)<5 or not requested:
        return {}
    base=pts.copy()
    minimum=max(5,int(np.ceil(.3*len(pts))))
    out={}
    for j in range(seed-1,min(requested)-1,-1):
        if scenes[j]!=scenes[j+1]:
            break
        cfg=dict(winSize=(15,15),maxLevel=2)
        nxt,ok,err=cv2.calcOpticalFlowPyrLK(frames[j+1],frames[j],pts,None,**cfg)
        back,rev,_=cv2.calcOpticalFlowPyrLK(frames[j],frames[j+1],nxt,None,**cfg)
        valid=((ok[:,0]>0)&(rev[:,0]>0)&(err[:,0]<25)&
               (np.linalg.norm((back-pts)[:,0],axis=1)<1.25))
        if valid.sum()<minimum:
            break
        pts,base=nxt[valid],base[valid]
        delta=(pts-base)[:,0]
        move=np.median(delta,axis=0)
        if np.median(np.linalg.norm(delta-move,axis=1))>max(4,.2*box[3]):
            break
        x,y,w,h=box
        x,y=float(x+move[0]),float(y+move[1])
        if not 0<=x+w/2<frames[j].shape[1] or not 0<=y+h/2<frames[j].shape[0]:
            break
        if j in requested:
            out[j]=dict(rect=[x,y,w,h],support=len(pts),seed=seed)
    return out


def overlap(a,b):
    x,y,w,h=a
    i,j,u,v=b
    area=max(0,min(x+w,i+u)-max(x,i))*max(0,min(y+h,j+v)-max(y,j))
    return area/(w*h+u*v-area)


def frames_for(path,start,stop):
    cap=cv2.VideoCapture(str(path))
    guard=SceneChangeGuard()
    frames,scenes={},{}
    try:
        for j in range(stop):
            if j<start:
                if not cap.grab():
                    raise ValueError('Truncated prefix')
                continue
            ok,img=cap.read()
            if not ok or img.shape[:2]!=(360,640):
                raise ValueError('Unexpected geometry')
            guard.update(img)
            frames[j]=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            scenes[j]=guard.cuts
    finally:
        cap.release()
    return frames,scenes


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    groups=bout_cache.plan()
    data=fit.inputs()
    truth=fit.annotations(list(groups),data)
    write_json(OUT/'plan.json',dict(script=sha256(__file__),sources=sorted(groups),
        method='sparse backward KLT on pre-onset prefix, first box within final second per ID',
        scope='training-fold-only provisional spatial supervision',inference=False))
    proposed={}
    diagnostics=[]
    with ZipFile(boxes.ROOT/'actions_bboxes.zip') as act, ZipFile(boxes.ROOT/'person_bboxes.zip') as people:
        for k,r in sorted(groups.items()):
            path=boxes.ROOT/(k+'.avi')
            if sha256(path)!=r['digest']:
                raise ValueError('Video drift')
            n,_,a,_,b=min((v for v in boxes.rows(act,f'actions_annotations/{k}_act.txt',5)
                          if v[3]=='fight'),key=lambda v:int(v[0]))
            n=int(n)
            _,t,c,_,idx=data[k]
            mapping={int(u):j for j,u in enumerate(idx) if 1<=c-float(t[j])<=3}
            if not mapping:
                continue
            records={who:{} for who in (a,b)}
            for frame,x,y,w,h,kind,who in boxes.rows(people,f'annotation/{k}_ann.txt',7):
                if who in records and kind=='person' and min(int(w),int(h))>0:
                    records[who][int(frame)]=list(map(int,(x,y,w,h)))
            frames,scenes=frames_for(path,min(mapping),n)
            out={}
            for who,known in records.items():
                seed=min((j for j in known if n-r['fps']<j<n),default=None)
                if seed is None or seed<=max(mapping):
                    continue
                tracked=walk(frames,scenes,seed,known[seed],mapping)
                for j,item in tracked.items():
                    tick=mapping[j]
                    if j in known:
                        diagnostics.append(dict(key=k,tick=tick,who=who,iou=overlap(item['rect'],known[j]),
                                                baseline=overlap(known[seed],known[j])))
                    else:
                        out.setdefault(str(tick),[]).append(dict(**item,frame=j,who=who))
            proposed[k]=out
            print(k,len(truth[k]),len(out),flush=True)
    write_json(OUT/'provisional.json',proposed)
    write_json(OUT/'masked_check.json',diagnostics)
    print('matched',len(diagnostics),'new',sum(len(v) for row in proposed.values() for v in row.values()))


if __name__=='__main__':
    run()
