"""Full-width motion at original decision times, with no detector dependency."""
from pathlib import Path
import time
import cv2
import numpy as np
from src import delivery_train as d, interaction_views as view
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.foundation_io import sha256,write_json

ROOT=Path('outputs/field_20261223')
SIZE=(256,144)
GRID=(32,18)
Y,X=np.mgrid[4:144:8,4:256:8]
POINTS=np.stack((X,Y),axis=2).astype(np.float32)


def sources():
    rows={r['key']:r for r in d.read(d.extra.sf.ROOT/'frames.json')}
    rows.update({r['key']:r for r in d.read(d.extra.OUT/'protocol.json')['inputs']})
    evaluation={r['key']:r for r in d.read(d.OUT/'crossing/results.json')}
    groups=d.read(d.mem.tr.ind.ec.ctl.ROOT/'plan.json')['stages']+[d.read(d.mem.OUT/'control_plan.json')['rows']]
    for group in groups:
        for r in group:
            k=r['video_id']
            if k in rows:
                raise ValueError('Duplicate '+k)
            rows[k]=dict(key=k,video=r['video'],digest=r['content_sha256'],times=evaluation[k]['times'])
    if len(rows)!=145 or len(set(r['digest'] for r in rows.values()))!=len(rows):
        raise ValueError('Roster mismatch')
    for k,r in evaluation.items():
        if rows[k]['times']!=r['times']:
            raise ValueError('Clock drift '+k)
    return rows


def measure(old,now,engine):
    # Work backwards from current locations, reverse sign for forward velocity.
    back=engine.calc(now,old,None)
    v=cv2.resize(back,GRID,interpolation=cv2.INTER_AREA)
    q=POINTS+v
    gx=cv2.Sobel(now,cv2.CV_32F,1,0)
    gy=cv2.Sobel(now,cv2.CV_32F,0,1)
    texture=cv2.resize(abs(gx)+abs(gy),GRID,interpolation=cv2.INTER_AREA)
    good=(texture>12)&(q[:,:,0]>=0)&(q[:,:,0]<256)&(q[:,:,1]>=0)&(q[:,:,1]<144)
    if good.sum()<16:
        return None
    m,inliers=cv2.estimateAffinePartial2D(q[good],POINTS[good],method=cv2.RANSAC,
                                         ransacReprojThreshold=1.25,maxIters=80,refineIters=4)
    if m is None or inliers.sum()<.45*good.sum():
        return None
    residual=POINTS-(q@m[:,:2].T+m[:,2])
    residual[~good]=0
    return residual


def extract(r,engine):
    if sha256(r['video'])!=r['digest']:
        raise ValueError('Recording changed')
    cap=cv2.VideoCapture(str(r['video']))
    fps=cap.get(5)
    cap.release()
    if not np.isfinite(fps) or fps<8:
        raise ValueError('FPS')
    ids=d.extra.sf.frame_numbers(r['times'],fps)
    lag=max(1,round(.125*fps))
    wanted=set(ids)
    earlier={i-lag for i in ids[1:] if i-lag>=ids[0]}
    guard=SceneChangeGuard()
    cache={}
    segment=[]
    fields=[]
    valid=[]
    for i,im in view.frames(r['video'],wanted|earlier):
        small=cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        guard.update(small)
        cache[i]=(gray,guard.cuts)
        if i in wanted:
            f=None
            if i-lag in cache and cache[i-lag][1]==guard.cuts:
                f=measure(cache[i-lag][0],gray,engine)
            fields.append(np.zeros_like(POINTS) if f is None else f*fps/lag)
            valid.append(f is not None)
            segment.append(guard.cuts)
            cache={j:v for j,v in cache.items() if j>=i}
    if len(fields)!=len(ids) or not np.isfinite(fields).all():
        raise ValueError('Incomplete flow')
    return dict(v=np.asarray(fields,np.float32),valid=valid,segment=segment,idx=ids,fps=fps)


def run():
    cv2.setNumThreads(1)
    engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    rows=sources()
    write_json(ROOT/'plan.json',dict(script=sha256(__file__),size=SIZE,grid=GRID,primary='full',
        comparison='central 18 columns',delay=.2,training='five folds, crossing loss on delayed targets',
        threshold='strict dev negative maximum',sources={k:r['digest'] for k,r in rows.items()}))
    checks={}
    start=time.perf_counter()
    for i,(k,r) in enumerate(rows.items(),1):
        p=ROOT/(k+'.npz')
        if not p.exists():
            with p.with_suffix('.tmp').open('wb') as handle:
                np.savez_compressed(handle,**extract(r,engine),digest=r['digest'])
            p.with_suffix('.tmp').replace(p)
        with np.load(p,allow_pickle=False) as z:
            if str(z['digest'])!=r['digest'] or not np.array_equal(z['idx'],d.extra.sf.frame_numbers(r['times'],float(z['fps']))):
                raise ValueError('Changed cache')
        checks[k]=sha256(p)
        if i%10==0 or i==len(rows):
            print(i,k,round(time.perf_counter()-start,1),flush=True)
    write_json(ROOT/'hashes.json',checks)


if __name__=='__main__':
    run()
