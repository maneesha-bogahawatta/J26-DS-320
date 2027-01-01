"""UT pre-activity audit without publisher localization. Diagnostic, no contact ground truth."""
import json
import cv2
import numpy as np
import torch
from src import interaction_views as view, interaction_rank as rank
from src.foundation_io import sha256,write_json

ROOT=view.ROOT/'blind'


def samples(events,fps):
    # Equal observation times for both views. Keep simultaneous events to report ambiguity.
    return {i:rows for i,v in view.schedule(events,fps).items()
            if (rows:=[a for a in v if a['phase']=='pre'])}


def run():
    rows=view.workbook()
    plan=rank.read(view.ROOT/'ut/plan.json')
    write_json(ROOT/'plan.json',dict(script=sha256(__file__),reference=sha256(view.ROOT/'ut/plan.json'),
                        groups=sha256(view.ROOT/'ut/hashes.json'),method='no activity boxes'))
    cv2.setNumThreads(1)
    detector=view.det.detector()
    embed=view.Embed()
    receipts={}
    blind={}
    for k,h in plan['source'].items():
        p=view.DATA/(k+'.avi')
        dest=ROOT/(k+'.npz')
        if sha256(p)!=h:
            raise ValueError('Changed UT sequence')
        cap=cv2.VideoCapture(str(p))
        fps=cap.get(5)
        cap.release()
        seq=samples([e for e in rows if e['key']==k],fps)
        if not dest.exists():
            meta,x=[],[]
            for idx,frame in view.frames(p,seq):
                b=view.people(view.det.observe(detector,frame))
                if b:
                    x.append(embed(frame,b))
                    meta.append(idx)
            view.save(dest,meta,x)
        receipts[k]=sha256(dest)
        with np.load(dest,allow_pickle=False) as z:
            for idx,val in zip(json.loads(str(z['meta'])),z['x'],strict=True):
                blind[k,idx]=val.astype(float)
        print(k,flush=True)
    write_json(ROOT/'hashes.json',receipts)
    torch.set_num_threads(1)
    observed={}
    for k in plan['source']:
        src=view.ROOT/'ut'/(k+'.npz')
        if sha256(src)!=rank.read(view.ROOT/'ut/hashes.json')[k]:
            raise ValueError('Reference changed')
        with np.load(src,allow_pickle=False) as z:
            for r,val in zip(json.loads(str(z['meta'])),z['x'],strict=True):
                key=k,r['frame']
                if r['phase']=='pre' and key in blind:
                    observed.setdefault(r['uid'],[]).append((val.astype(float),blind[key]))
    pairs=[r for r in rows if r['uid'] in observed]
    y=np.array([int(r['action'] in (2,4,5)) for r in pairs])
    ids=np.array([r['key'] for r in pairs])
    scene=np.array([r['scene'] for r in pairs])
    stats={}
    for j,label in enumerate(['publisher','blind']):
        tensor=np.stack([np.array(observed[r['uid']])[:,j].mean(0) for r in pairs])
        for kind in rank.VARIANTS:
            x=rank.representation(tensor,kind)
            scores=np.empty(len(x))
            for split in (0,1):
                train=scene!=split
                m=rank.fit(x[train],y[train],ids[train])
                if set(m['sources'])&set(ids[~train]):
                    raise ValueError('Overlap')
                scores[~train]=x[~train]@m['beta']-m['level']
            s=rank.rank(scores,y,ids)
            stats[label+'_'+kind]=dict(s,by_scene=[rank.rank(scores[scene==i],y[scene==i],ids[scene==i])['mean']
                                                    for i in (0,1)])
    print(len(pairs),[(k,round(v['mean'],4),v['n']) for k,v in stats.items()])
    write_json(ROOT/'comparison.json',dict(stats=stats,actions=len(pairs),positive=int(y.sum()),
         common_frames=sum(map(len,observed.values())),verified_contact=False))


if __name__=='__main__':
    run()
