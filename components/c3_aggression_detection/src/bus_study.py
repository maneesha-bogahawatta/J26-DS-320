"""Exploratory Bus Violence study. No direct contact labels or operational use."""
from collections import Counter
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from src.bus_frames import ARCH, OUT, archive
from src.redid26_v1_inputs import timeline
from src.rgb_onset_features import clip_frame_indices
from src.predict_advanced import CausalDecision

V1 = Path('outputs/provisional_cpu_trial_v1/experimental_head.pt')


def measurements(sample):
    # 2D proximity only. A collision in image space can be an occlusion.
    mask = sample[:,:,2] >= .45
    keep = mask[:,5] & mask[:,6]
    points = sample[keep,:,:2]
    visible = mask[keep]
    centres = points[:,5:7].mean(1)
    widths = np.linalg.norm(points[:,5]-points[:,6],axis=1)
    pairs = []
    for i, width in enumerate(widths):
        if width < 12:
            continue
        for j, other in enumerate(widths):
            if i == j or other < 12 or max(width,other)>2*min(width,other):
                continue
            size=(width+other)/2
            gap=np.linalg.norm(centres[i]-centres[j])/size
            if gap < .5 or gap > 4:
                continue
            targets = points[j,:7][visible[j,:7]]
            for wrist in (9,10):
                if not visible[i,wrist] or not visible[i,wrist-2]:
                    continue
                hand=points[i,wrist]
                distance=np.linalg.norm(targets-hand,axis=1).min()/size
                reach=np.linalg.norm(hand-centres[i])/size
                pairs.append((distance,reach,gap,centres[i],centres[j],size))
    return sorted(pairs,key=lambda r:r[0])


def proposal(series):
    # Only a transition with a similar ordered pair in both samples.
    for t, now in enumerate(series):
        for d,r,g,a,b,w in now:
            if d>.4 or r<.7:
                continue
            if t==0:
                return None,'ambiguous_at_start'
            for old,_,_,u,v,z in series[t-1]:
                if old>.65 and max(np.linalg.norm(a-u),np.linalg.norm(b-v))<.65*min(w,z):
                    return 4*t,'provisional_2d_proxy'
            return None,'ambiguous_history'
    return None,'no_clear_transition'


def vector(series):
    # Full-clip summary for a separate clip classification experiment only.
    x=np.array([[min(s[0][0],3),min(s[0][1],3),s[0][2],1] if s else [3,0,4,0]
                for s in series])
    return np.concatenate([x.mean(0),x.std(0),x.min(0),x.max(0),np.abs(np.diff(x,axis=0)).mean(0)])


def support(n,fps,threshold):
    # Upper bound on availability. This never substitutes predictions for real scores.
    times=timeline(fps,n/fps)
    valid=[i for i in times if clip_frame_indices(i,0,fps) is not None]
    policy=CausalDecision((threshold,1.000001))
    earliest=None
    for i in times:
        _,_,alarm=policy.update(i/fps,(1.,0.) if i in valid else None,i in valid,0,None)
        if alarm:
            earliest=i/fps
            break
    return len(valid),earliest


def fit(x,y):
    mean=x.mean(0)
    std=x.std(0).clamp_min(.01)
    z=(x-mean)/std
    w=torch.zeros(x.size(1),requires_grad=True,dtype=x.dtype)
    b=torch.zeros((),requires_grad=True,dtype=x.dtype)
    opt=torch.optim.LBFGS([w,b],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z@w+b,y)+.01*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(mean=mean,std=std,w=w.detach(),b=b.detach())


def run():
    if not ARCH.exists():
        raise FileNotFoundError('Complete verified archive required')
    torch.set_num_threads(2)
    threshold=torch.load(V1,map_location='cpu',weights_only=True)['threshold']
    rows=[]
    features=[]
    with archive() as z:
        train,test=[z.read(k+'.txt').decode().splitlines() for k in ('train','test')]
        members={Path(e.filename).name:e for e in z.infolist() if e.filename.endswith('.mp4')}
        if len(set(train))!=1120 or len(set(test))!=280 or set(train)&set(test) or set(train+test)!=set(members):
            raise ValueError('Unexpected split')
        for name in train+test:
            with np.load(OUT/'poses'/(Path(name).stem+'.npz'),allow_pickle=False) as f:
                e=members[name]
                sha=str(f['sha'])
                if int(f['crc'])!=e.CRC or hashlib.sha256(z.read(e)).hexdigest()!=sha:
                    raise ValueError('Clip mismatch')
                n,fps=int(f['n']),float(f['fps'])
                series=[measurements(frame) for frame in f['pose']]
            if not fps>0 or len(series)!=(n+3)//4:
                raise ValueError(name)
            positive=name.startswith('VIOLENCE_')
            frame,status=proposal(series) if positive else (None,'publisher_negative')
            count,earliest=support(n,fps,threshold)
            features.append(vector(series))
            rows.append(dict(clip=name,split='train' if name in train else 'test',sha256=sha,
                 violent=int(positive),fps=fps,frames=n,seconds=n/fps,
                 provisional_frame=frame,provisional_s=None if frame is None else frame/fps,
                 status=status,verified=False,v1_windows=count,v1_alarm_possible=earliest is not None,
                 v1_timely_possible=earliest is not None and frame is not None and frame/fps-earliest>=1))
    if sum(r['violent'] for r in rows)!=700:
        raise ValueError('Class counts')
    with (OUT/'provisional.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    seen=set()
    ids=[]
    for i,r in enumerate(rows):
        if r['sha256'] not in seen:
            ids.append(i)
            seen.add(r['sha256'])
    tr=[i for i in ids if rows[i]['split']=='train']
    te=[i for i in ids if rows[i]['split']=='test']
    x=torch.tensor(np.stack(features),dtype=torch.float64)
    y=torch.tensor([r['violent'] for r in rows],dtype=x.dtype)
    state=fit(x[tr],y[tr])
    torch.save(dict(task='clip_classification_only',state=state),OUT/'clip_only.pt')
    scores=((x[te]-state['mean'])/state['std']@state['w']+state['b']).sigmoid()
    if not torch.isfinite(scores).all():
        raise ValueError('Nonfinite scores')
    pred=scores>=.5
    actual=y[te].bool()
    tn,fp,fn,tp=torch.bincount(2*actual.long()+pred.long(),minlength=4).tolist()
    summary=dict(train=len(tr),test=len(te),duplicates=len(rows)-len(ids),
        clip_only=dict(tn=tn,fp=fp,fn=fn,tp=tp,recall=tp/(tp+fn),precision=tp/max(1,tp+fp),
                       accuracy=(tp+tn)/len(te)),status=Counter(r['status'] for r in rows),
        fps=Counter(r['fps'] for r in rows),frames=Counter(r['frames'] for r in rows),
        max_s=max(r['seconds'] for r in rows),min_s=min(r['seconds'] for r in rows),
        proxy_ge_1s=sum((r['provisional_s'] or 0)>=1 for r in rows),
        test_proxy_ge_1s=sum((rows[i]['provisional_s'] or 0)>=1 for i in te),
        v1_windows=Counter(r['v1_windows'] for r in rows),
        v1_alarm_possible=sum(r['v1_alarm_possible'] for r in rows),
        v1_timely_possible=sum(r['v1_timely_possible'] for r in rows),
        test_control_seconds=sum(rows[i]['seconds'] for i in te if not rows[i]['violent']),
        first_warning_recall=None,false_alarms_per_hour=None,independent_event_split_verified=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    run()
