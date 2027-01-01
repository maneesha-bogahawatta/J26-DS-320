"""Offline resolution ablation. Target-conditioned decoding is diagnostic only."""
import io
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from src import interaction_views as iv
from src.foundation_io import sha256,write_json,write_new

det=iv.det
read=det.raw.read
OUT=Path('outputs/pose_resolution_20261226')


def target_slice(r):
    t=np.asarray(r['times'])
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0) or t[-1]>=r['end']:
        raise ValueError('Clock drift')
    ids=np.flatnonzero((r['end']-t>=1)&(r['end']-t<=3))
    if not len(ids):
        raise ValueError('No window')
    return slice(max(0,int(ids[0])-5),int(ids[-1])+1)


def run():
    model=det.detector()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    params=dict(det.PARAMS,imgsz=1280)
    hashes=read(det.OUT/'hashes.json')
    sources=[r for r in read(det.sf.ROOT/'frames.json') if r['label']['contact_s'] is not None]
    if len(sources)!=26:
        raise ValueError('Roster')
    write_json(OUT/'plan.json',dict(implementation=sha256(__file__),weight=det.SHA,params=params,
        population=[r['key'] for r in sources],diagnostic=True,history=5))
    receipts={}
    for r in sources:
        k=r['key']
        original=det.OUT/(k+'.npz')
        if sha256(original)!=hashes[k] or sha256(r['video'])!=r['digest']:
            raise ValueError('Input changed')
        sl=target_slice(r)
        with np.load(original) as z:
            idx=z['idx'][sl]
            if str(z['digest'])!=r['digest'] or not np.array_equal(z['times'],r['times']):
                raise ValueError('Cache mismatch')
        path=OUT/(k+'.npz')
        if not path.exists():
            obs=[]
            off=[0]
            elapsed=[]
            for n,frame in iv.frames(r['video'],idx):
                if idx[len(obs)]!=n:
                    raise ValueError('Frame mismatch')
                start=time.perf_counter()
                pred=model.predict(frame,**params)[0]
                boxes=pred.boxes.data.cpu().numpy()[:,:5]
                joints=pred.keypoints.data.cpu().numpy().reshape(len(boxes),51)
                obs.append(np.column_stack([boxes,joints]))
                elapsed.append(time.perf_counter()-start)
                off.append(off[-1]+len(boxes))
            if len(obs)!=len(idx):
                raise ValueError('Truncated sample')
            buf=io.BytesIO()
            np.savez(buf,observed=np.concatenate(obs),offsets=off,idx=idx,elapsed=elapsed,source=hashes[k])
            write_new(path,buf.getvalue())
        receipts[k]=sha256(path)
        print(k,len(idx),flush=True)
    write_json(OUT/'hashes.json',receipts)


if __name__=='__main__':
    run()
