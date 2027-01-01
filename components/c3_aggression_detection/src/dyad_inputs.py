"""Complete the 2.5 Hz UT observation streams, reusing the audited prefix detections."""
from pathlib import Path
import numpy as np
import cv2
from src import interaction_views as iv
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.foundation_io import sha256,write_json

det=iv.det
read=det.raw.read
ROOT=Path('outputs/dyad_20261219')
UT=ROOT/'ut'


def extend(row,model,digest):
    path=det.OUT/(row['key']+'.npz')
    video=Path(row['video'])
    if sha256(path)!=digest or sha256(video)!=row['digest']:
        raise ValueError('Source drift')
    with np.load(path,allow_pickle=False) as z:
        fps=float(z['fps'])
        prefix,off,boxes=z['idx'],z['offsets'],z['observed']
        if str(z['weights'])!=det.SHA or not np.array_equal(z['times'],row['times']):
            raise ValueError('Detector drift')
    cap=cv2.VideoCapture(str(video))
    if fps!=cap.get(5):
        raise ValueError('Changed FPS')
    n=int(cap.get(7))
    cap.release()
    frames=np.arange(0,n,round(.4*fps))
    if not np.array_equal(frames[:len(prefix)],prefix):
        raise ValueError('Unexpected prefix clock')
    guard=SceneChangeGuard()
    cuts,detected,offsets=[],[],[0]
    for j,(number,im) in enumerate(iv.frames(video,frames)):
        guard.update(im)
        x=boxes[off[j]:off[j+1]] if j<len(prefix) else det.observe(model,im)
        cuts.append(guard.cuts)
        detected.append(x)
        offsets.append(offsets[-1]+len(x))
    return dict(observed=np.concatenate(detected),offsets=offsets,idx=frames,times=frames/fps,segment=cuts,
                digest=row['digest'],wh=im.shape[:2][::-1],fps=fps,weight=det.SHA,reused=len(prefix))


def run():
    cv2.setNumThreads(1)
    sources=[r for r in read(det.OUT/'sources.json')['sources'] if r['role']=='proxy']
    if len(sources)!=20 or len({r['digest'] for r in sources})!=20:
        raise ValueError('Unexpected inventory')
    hashes=read(det.OUT/'hashes.json')
    write_json(UT/'plan.json',dict(code=sha256(__file__),detector=sha256(det.__file__),weight=det.SHA,
          prefixes={r['key']:hashes[r['key']] for r in sources}))
    yolo=det.detector()
    receipts={}
    for row in sources:
        k=row['key']
        p=UT/(k+'.npz')
        if not p.exists():
            result=extend(row,yolo,hashes[k])
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez(f,**result)
            p.with_suffix('.tmp').replace(p)
        receipts[k]=sha256(p)
        print(k,flush=True)
    write_json(UT/'hashes.json',receipts)


if __name__=='__main__':
    run()
