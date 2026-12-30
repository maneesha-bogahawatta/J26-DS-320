"""Matched normal scenes from the UCF training split only."""
import io
import json
import numpy as np
import cv2
from src import uca_video_cache as v
from src.foundation_io import sha256,write_json,write_new

OUT=v.fetch.OUT/'normal'


def run():
    cv2.setNumThreads(1)
    source=v.fetch.PILOT
    train,test=[{v.fetch.Path(s.strip()).name for s in (source/f'Anomaly_{q}.txt').read_text().splitlines()}
                for q in ['Train','Test']]
    rows=[r for r in json.loads((source/'pilot.json').read_text()) if r['role']=='fit']
    checks=json.loads((source/'hashes.json').read_text())
    cfg=json.loads((v.sf.WEIGHTS/'preprocessor_config.json').read_text())
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    model=v.sf.session('vision')
    receipts={}
    for r in rows:
        name=r['name']
        path=source/name
        if (name not in train or name in test or not name.startswith('Normal_Videos') or
            sha256(path)!=checks[r['path']]):
            raise ValueError('Training normal mismatch')
        cap=cv2.VideoCapture(str(path))
        fps,n=cap.get(5),int(cap.get(7))
        cap.release()
        k=path.stem
        target=OUT/(k+'.npz')
        ids=np.arange(0,min(n,round(fps*24)),round(fps*.4))
        if not target.exists():
            x=[]
            cuts=[]
            guard=v.SceneChangeGuard()
            for i,frame in v.iv.frames(path,ids):
                if i!=ids[len(x)]:
                    raise ValueError('Frame error')
                guard.update(frame)
                cuts.append(guard.cuts)
                x.append(v.actor_teacher.encode(frame,model,mean,std))
            buf=io.BytesIO()
            np.savez(buf,ids=ids,x=np.stack(x),segment=cuts,fps=fps,digest=checks[r['path']],encoder=v.sf.HASHES['vision'])
            write_new(target,buf.getvalue())
        with np.load(target) as z:
            if (str(z['digest'])!=checks[r['path']] or str(z['encoder'])!=v.sf.HASHES['vision']
                or not np.array_equal(z['ids'],ids) or len(z['x'])!=len(ids)):
                raise ValueError('Cache error')
        receipts[k]=sha256(target)
        print(k,len(ids),flush=True)
    if len(receipts)!=12:
        raise ValueError('Incomplete normal bank')
    write_json(OUT/'hashes.json',receipts)


if __name__=='__main__':
    run()
