"""Sample matched visible C3 training examples. No access to evaluation-only controls."""
from pathlib import Path
import cv2
import numpy as np
from src import interaction_replay as rp
from src.foundation_io import sha256,write_json

ROOT=rp.view.ROOT/'adapt'
read=rp.read


def choose(times,segments,offsets,boxes,contact):
    # Sample high rises so the learning task resembles the proposal gate. Never
    # replace a target by an earlier image outside the requested time range.
    choices={}
    for j,t in enumerate(times):
        start=j
        while start>0 and t-times[start-1]<=5 and segments[start-1]==segments[j] and times[start]-times[start-1]<=.65:
            start-=1
        if j-start<3:
            continue
        sel=rp.pick(t,times,segments,offsets,boxes)
        if not sel:
            continue
        i,b=sel
        gap=np.inf if contact is None else contact-times[i]
        label=1 if 1.2<=gap<=3 else 0 if gap>3 else None
        if label is None or (contact and label==0 and contact-t<=3):
            continue
        prior=[sum((v[3]-v[1])*v[4] for v in rp.view.people(boxes[offsets[h]:offsets[h+1]]))
               for h in range(start,j-1)]
        strength=sum((v[3]-v[1])*v[4] for v in b)
        diff=float(strength-np.median(prior))
        if i not in choices or choices[i][0]<diff:
            choices[i]=(diff,label,b)
    selected={}
    for i,(strength,y,b) in sorted(choices.items(),key=lambda kv:-kv[1][0]):
        peers=[j for j in selected if selected[j][0]==y]
        if len(peers)<(3 if y else 6) and all(abs(times[i]-times[j])>=(.35 if y else 1.) for j in peers):
            selected[i]=(y,b)
    return selected


def run():
    cv2.setNumThreads(1)
    plan=read(rp.trial.ROOT/'protocol.json')['plan']
    # Only these sources may ever enter a fit fold. Re-select by fold inside training.
    allowed=sorted({k for i in range(5) for k in rp.trial.base.dt.partitions(plan,i)[0]})
    det=rp.view.det
    rows={r['key']:r for r in read(det.OUT/'sources.json')['sources']}
    hashes=read(det.OUT/'hashes.json')
    write_json(ROOT/'inputs.json',dict(plan=plan,allowed=allowed,code=sha256(__file__),
               crop=sha256(rp.view.__file__),selector=sha256(rp.__file__)))
    embed=rp.view.Embed()
    receipt={}
    for k in allowed:
        p=det.OUT/(k+'.npz')
        r=rows[k]
        if sha256(p)!=hashes[k] or sha256(Path(r['video']))!=r['digest'] or r['role'] not in ('train','main'):
            raise ValueError('Input drift')
        dest=ROOT/(k+'.npz')
        if not dest.exists():
            with np.load(p,allow_pickle=False) as z:
                times=z['times']
                idx=z['idx']
                picked=choose(times,z['segment'],z['offsets'],z['observed'],r['label']['contact_s'])
            selected={int(idx[i]):(i,y,b) for i,(y,b) in picked.items()}
            meta,features=[],[]
            for n,im in rp.view.frames(r['video'],selected):
                i,y,b=selected[n]
                meta.append(dict(t=float(times[i]),label=y,people=len(b)))
                features.append(embed(im,b))
            rp.view.save(dest,meta,features)
        receipt[k]=sha256(dest)
        print(k,flush=True)
    write_json(ROOT/'hashes.json',receipt)


if __name__=='__main__':
    run()
