"""Cache full decision histories for previously assessed, weak-negative UBI excerpts."""
from pathlib import Path
import cv2
import numpy as np
from src import approach_extra as extra, local_flow as lf
from src.foundation_io import sha256,write_json

ROOT=lf.OUT/'extra'


def run():
    cv2.setNumThreads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    plan=lf.det.raw.read(extra.OUT/'protocol.json')
    rows,_=extra.plan()
    if plan['inputs']!=rows:
        raise ValueError('Validation roster drift')
    write_json(ROOT/'plan.json',dict(reference=sha256(extra.OUT/'protocol.json'),script=sha256(__file__),
        flow=sha256(lf.__file__),detector=sha256(lf.det.__file__),weights=lf.det.SHA))
    model=lf.det.detector()
    hashes={}
    for i,r in enumerate(rows):
        k=r['key']
        p=ROOT/(k+'.npz')
        if not p.exists():
            detection=lf.det.extract(r,model)
            x=lf.extract(r,detection)
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez(f,features=x,**detection)
            p.with_suffix('.tmp').replace(p)
        hashes[k]=sha256(p)
        print(i+1,k,flush=True)
    write_json(ROOT/'hashes.json',hashes)


if __name__=='__main__':
    run()
