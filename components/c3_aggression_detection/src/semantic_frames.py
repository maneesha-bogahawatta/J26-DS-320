"""Frozen CPU image features at the original C3 comparison timestamps."""
import sys
import json
import time
import zipfile
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from src.foundation_io import sha256, write_json

WEIGHTS=Path('data/clip_cpu_20261219')
ROOT=Path('outputs/semantic_20261219')
REV='6b7c523703ae26e39be4b03774966f8571c7f523'
HASHES={'vision':'583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299',
        'text':'73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a'}
sys.path.insert(0,str((WEIGHTS/'libs').resolve()))


def session(kind):
    import onnxruntime as ort
    p=WEIGHTS/(kind+'_model_quantized.onnx')
    if sha256(p)!=HASHES[kind]:
        raise ValueError('Checkpoint hash mismatch')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(p),opt,providers=['CPUExecutionProvider'])


def sources():
    from src.interval_transfer import b,add_normal
    from src.interval_recount import extra
    from src.lock_splits import load_locked
    roster,_=b.split_plan()
    cache=b.inputs(roster)
    fit,dev=add_normal(cache)
    more=extra()
    cache.update(more)
    locked={r['video_id']:r for r in load_locked(b.P.LOCKED)}
    rows=[]
    for k,(c,_,_,label) in cache.items():
        if k in roster:
            r=roster[k]
            video,digest=r['video'],r['digest']
            role='main'
        else:
            r=locked[k]
            if r['split']!=('val' if k in more else 'train'):
                raise ValueError('Unexpected split')
            video,digest=r['video'],r['content_sha256']
            role='extra' if k in more else 'train' if k in fit else 'dev'
        rows.append(dict(key=k,video=video,digest=digest,role=role,start=c['start'],end=c['end'],
            label=label,times=[row['t_s'] for row in c['records']]))
    if len(rows)!=85 or len(set(r['digest'] for r in rows))!=len(rows):
        raise ValueError('Unexpected roster')
    return rows


def frame_numbers(times,fps):
    a=np.floor(np.array(times)*fps+1e-7).astype(np.int64)
    if not len(a) or a[0]<0 or np.any(np.diff(a)<=0) or np.any(a/fps>np.array(times)+1e-7):
        raise ValueError('Invalid timestamps')
    return a


def extract(r,model,mean,std):
    if sha256(Path(r['video']))!=r['digest']:
        raise ValueError('Source changed '+r['key'])
    cap=cv2.VideoCapture(r['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps=cap.get(5)
        if not cap.isOpened() or fps<5:
            raise ValueError('Bad file '+r['key'])
        ids=frame_numbers(r['times'],fps)
        pos=0
        if ids[0]>0:
            if not cap.set(1,int(ids[0])) or abs(cap.get(1)-ids[0])>.01:
                raise ValueError('Seek failure')
            pos=ids[0]
        features=[]
        for number in ids:
            while pos<number:
                if not cap.grab():
                    raise ValueError('Incomplete '+r['key'])
                pos+=1
            ok,frame=cap.read()
            pos+=1
            if not ok:
                raise ValueError('Missing frame '+r['key'])
            im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            im=ImageOps.fit(im,(224,224),method=Image.Resampling.BICUBIC)
            x=(np.asarray(im,dtype=np.float32)/255-mean)/std
            # Single-frame calls prevent dynamic quantisation across time.
            v=model.run(None,{'pixel_values':x.transpose(2,0,1)[None].copy()})[0]
            if v.shape!=(1,512) or not np.isfinite(v).all():
                raise ValueError(v.shape)
            features.append(v[0])
        return np.stack(features),ids,fps
    finally:
        cap.release()


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    cfg=json.loads((WEIGHTS/'preprocessor_config.json').read_text())
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    rows=sources()
    plan=ROOT/'frames.json'
    if not plan.exists():
        write_json(plan,rows)
    elif rows!=json.loads(plan.read_text()):
        raise ValueError('Plan mismatch')
    model=session('vision')
    start=time.monotonic()
    for i,r in enumerate(rows):
        p=ROOT/(r['key']+'.npz')
        if not p.exists():
            z,idx,fps=extract(r,model,mean,std)
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez(f,x=z,idx=idx,fps=fps,source=r['digest'],model=HASHES['vision'])
            p.with_suffix('.tmp').replace(p)
            print(i+1,r['key'],len(z),round(time.monotonic()-start,2),flush=True)
    write_json(ROOT/'hashes.json',{r['key']:sha256(ROOT/(r['key']+'.npz')) for r in rows})


if __name__=='__main__':
    run()
