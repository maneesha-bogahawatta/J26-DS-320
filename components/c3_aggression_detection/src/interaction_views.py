"""Action-region supervision from published UT-Interaction labels. No contact labels here."""
import sys
from pathlib import Path
import cv2
import numpy as np
from src import approach_inputs as det, ut_external as ut
from src.foundation_io import sha256, write_json

ROOT=Path('outputs/interaction_20261219')
DATA=ut.D


def workbook():
    sys.path.insert(0,str(DATA/'xlrd-2.0.2-py2.py3-none-any.whl'))
    import xlrd
    rows=[]
    for j,s in enumerate(xlrd.open_workbook(str(DATA/'labels.xls')).sheets()):
        for i in range(2,s.nrows):
            k,a,t,u,*box=s.row_values(i)[1-j:9-j]
            if not k or k=='others:':
                continue
            if (not k.startswith('seq') or a not in range(6) or
                    not 0<=t<u or not (box[0]<box[2] and box[1]<box[3])):
                raise ValueError('Invalid activity')
            rows.append(dict(key=k,action=int(a),start=int(t),end=int(u),box=box,uid=f'{j}-{i}',scene=j))
    if len(rows)!=162 or len({r['key'] for r in rows})!=20:
        raise ValueError('Workbook changed')
    return rows


def schedule(events,fps):
    # Remove lead observations overlapping ANY other annotated activity.
    out={}
    for e in events:
        t,u=e['start'],e['end']
        for n in [t-round(d*fps) for d in (1.8,1.4,1.)]+[t+int((u-t)*p) for p in (.25,.5)]:
            if n<0 or (n<t and any(r['start']<=n<=r['end'] for r in events)):
                continue
            out.setdefault(n,[]).append(dict(e,frame=n,phase='pre' if n<t else 'active'))
    return out


def people(boxes,region=None):
    # Identical scale and framing at train and replay. Training boxes only select the actors.
    if not len(boxes):
        return []
    b=np.array(boxes)[:,:5]
    centres=(b[:,:2]+b[:,2:4])*.5
    h=b[:,3]-b[:,1]
    ok=(b[:,4]>=.16)&(h>=12)&(b[:,2]-b[:,0]>=3)&np.isfinite(b).all(1)
    if region is not None:
        ok &= ((centres>=region[:2])&(centres<=region[2:])).all(1)
    ids=np.flatnonzero(ok)
    if not len(ids):
        return []
    anchor=max(ids,key=lambda i:h[i]*b[i,4])
    others=[i for i in ids if i!=anchor and .45<=h[i]/h[anchor]<=2.2
            and np.linalg.norm(centres[i]-centres[anchor])<=1.6*h[anchor]]
    chosen=[anchor]
    if others:
        chosen.append(min(others,key=lambda i:np.linalg.norm(centres[i]-centres[anchor])))
    return b[chosen].tolist()


def crop_pair(frame,selected):
    b=np.asarray(selected,float)
    centre=((b[:,:2]+b[:,2:4])*.5).mean(0)
    size=max(2.*max(b[:,3]-b[:,1]),1.15*np.ptp(b[:,[0,2]]))
    scale=224/size
    matrix=np.column_stack([np.eye(2)*scale,112-centre*scale])
    rgb=cv2.warpAffine(frame,matrix,(224,224),borderMode=cv2.BORDER_REPLICATE)[:,:,::-1].copy()
    mask=np.zeros((224,224),np.float32)
    for row in b:
        lo,hi=np.rint((row[:4].reshape(2,2)-centre)*scale+112).astype(int)
        cv2.rectangle(mask,tuple(lo),tuple(hi),1.,-1)
    alpha=cv2.GaussianBlur(mask,(11,11),2)[:,:,None]
    blurred=cv2.resize(cv2.resize(rgb,(8,8),interpolation=cv2.INTER_AREA),(224,224))
    counter=np.rint(alpha*blurred+(1-alpha)*rgb).astype(np.uint8)
    return rgb,counter


class Embed:
    def __init__(self):
        sf=det.sf
        self.model=sf.session('vision')
        c=det.raw.read(sf.WEIGHTS/'preprocessor_config.json')
        self.mean,self.std=[np.array(c['image_'+k],np.float32) for k in ('mean','std')]

    def __call__(self,frame,selected):
        rows=[]
        for rgb in crop_pair(frame,selected):
            x=(rgb.astype(np.float32)/255-self.mean)/self.std
            v=self.model.run(None,{'pixel_values':x.transpose(2,0,1)[None].copy()})[0]
            if v.shape!=(1,512) or not np.isfinite(v).all() or not np.linalg.norm(v):
                raise ValueError('Embedding failure')
            rows.append(v[0]/np.linalg.norm(v))
        return np.stack(rows)


def frames(path,indices):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        pointer=0
        for n in sorted(set(indices)):
            while pointer<n:
                if not cap.grab():
                    raise ValueError('Missing frame')
                pointer+=1
            ok,im=cap.read()
            if not ok:
                raise ValueError('Decode error')
            yield n,im
            pointer+=1
    finally:
        cap.release()


def save(path,metadata,x):
    from json import dumps
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,meta=dumps(metadata),x=np.array(x,dtype=np.float32).reshape(-1,2,512))
    path.with_suffix('.tmp').replace(path)


def run():
    cv2.setNumThreads(1)
    folder=ROOT/'ut'
    folder.mkdir(parents=True,exist_ok=True)
    rows=workbook()
    sources={r['key']:r for r in det.raw.read(det.OUT/'sources.json')['sources'] if r['role']=='proxy'}
    write_json(folder/'plan.json',dict(script=sha256(__file__),book=sha256(DATA/'labels.xls'),
          detector=det.SHA,image=det.sf.HASHES['vision'],events=rows,source={k:r['digest'] for k,r in sources.items()}))
    yolo=det.detector()
    embed=Embed()
    hashes={}
    for i in range(1,21):
        k=f'seq{i}'
        p=folder/(k+'.npz')
        v=DATA/(k+'.avi')
        if sha256(v)!=sources[k]['digest']:
            raise ValueError('UT sequence changed')
        if not p.exists():
            cap=cv2.VideoCapture(str(v))
            fps=cap.get(5)
            cap.release()
            seq=schedule([e for e in rows if e['key']==k],fps)
            meta,features=[],[]
            for n,frame in frames(v,seq):
                boxes=det.observe(yolo,frame)
                for row in seq[n]:
                    choice=people(boxes,row['box'])
                    if choice:
                        features.append(embed(frame,choice))
                        meta.append(dict(row,people=len(choice)))
            save(p,meta,features)
        hashes[k]=sha256(p)
        print(k,flush=True)
    write_json(folder/'hashes.json',hashes)


if __name__=='__main__':
    run()
