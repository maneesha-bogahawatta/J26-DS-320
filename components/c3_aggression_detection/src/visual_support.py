"""Experimental warning veto from detected people, without participant labels."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from src import field_cache as fc, crowd_player as cp, pair_rank_trial as trial
from src.foundation_io import write_json,write_csv,sha256

ROOT=cp.cc.ROOT/'visual_support'
read=trial.read


def mask_for(shape,boxes):
    h,w=shape[:2]
    side=min(h,w)
    left,top=(w-side)//2,(h-side)//2
    m=np.zeros((h,w),np.uint8)
    for row in boxes:
        x,y,u,v=map(int,np.rint(row[:4]))
        x,y=max(x,left),max(y,top)
        u,v=min(u,left+side),min(v,top+side)
        if u>x and v>y:
            m[y:v,x:u]=255
    shifted=np.zeros_like(m)
    crop=np.s_[top:top+side,left:left+side]
    shifted[crop]=np.roll(m[crop],side//2,axis=1)
    return m,shifted


def decide(scores):
    original,hidden,shifted=scores
    return bool(hidden<min(original,shifted))


def inspect(history,axis,encode):
    t,scene,*_=history[-1]
    for clock,segment,frame,boxes in reversed(history):
        if t-clock>.6 or scene!=segment:
            break
        m,p=mask_for(frame.shape,boxes)
        if not m.any():
            continue
        if np.array_equal(m,p):
            break
        images=[frame]+[cv2.inpaint(frame,q,5,cv2.INPAINT_TELEA) for q in (m,p)]
        codes=torch.from_numpy(np.stack([encode(im) for im in images])).double()
        scores=(F.normalize(codes)@axis.double()).tolist()
        return dict(accept=decide(scores),time=clock,scores=scores,area=int(np.count_nonzero(m)),
                    overlap=int(np.count_nonzero(m&p)))
    return dict(accept=False,time=None,scores=None,area=0,overlap=0)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    events=read(trial.ROOT/'events.json')
    sources=fc.sources()
    sf=cp.vm.am.sf
    heads=[cp.vm.am.mc.DEST/f'fold{i}.pt' for i in range(5)]
    axes=[torch.load(p,weights_only=True,map_location='cpu')['heads']['contrast']['axis'] for p in heads]
    write_json(ROOT/'plan.json',dict(method='latest observed region within 600 ms, strict support',
        code=sha256(__file__),masks='YOLO only',posthoc=True,heads=[sha256(p) for p in heads],
        events=sha256(trial.ROOT/'events.json')))
    model=sf.session('vision')
    cfg=read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    encode=lambda frame:cp.vm.am.encode(frame,model,mean,std)
    banks=[trial.rp.ROOT,trial.rp.det.OUT,trial.dr.OLD.extra.ROOT]
    checks={d:read(d/'hashes.json') for d in banks}
    audit=[]
    for row in events:
        row['visual']=[]
        if not row['crowd']:
            continue
        k=row['key']
        src=sources[k]
        d=next(d for d in banks if k in checks[d])
        path=d/(k+'.npz')
        if sha256(path)!=checks[d][k] or sha256(src['video'])!=src['digest']:
            raise ValueError(k)
        with np.load(path,allow_pickle=False) as z:
            if str(z['digest'])!=src['digest'] or str(z['weights'])!=trial.rp.det.SHA:
                raise ValueError('Source mismatch')
            times,ids,off,obs,cuts=[z[a] for a in ('times','idx','offsets','observed','segment')]
            if np.any(ids/z['fps']>times+1e-7):
                raise ValueError('Future frame')
            wanted={int(idx):i for i,idx in enumerate(ids) if any(0<=t-times[i]<=.6 for t in row['crowd'])}
        cap=cv2.VideoCapture(src['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        history=[]
        try:
            for idx in range(max(wanted)+1):
                if not cap.grab():
                    raise ValueError('Decode')
                if idx not in wanted:
                    continue
                ok,frame=cap.retrieve()
                if not ok:
                    raise ValueError('Frame')
                i=wanted[idx]
                t=float(times[i])
                history.append((t,int(cuts[i]),frame,obs[off[i]:off[i+1]]))
                if t in row['crowd']:
                    out=inspect(history,axes[row['fold']],encode)
                    audit.append(dict(key=k,proposal=t,**out))
                    if out['accept']:
                        row['visual'].append(t)
        finally:
            cap.release()
    if len(audit)!=sum(len(r['crowd']) for r in events):
        raise ValueError('Proposal coverage')
    table=[trial.first_hits(events,k) for k in ('V1','crowd','visual')]
    write_json(ROOT/'audit.json',audit)
    write_csv(ROOT/'summary.csv',table)
    write_json(ROOT/'events.json',events)
    print(table)


if __name__=='__main__':
    main()
