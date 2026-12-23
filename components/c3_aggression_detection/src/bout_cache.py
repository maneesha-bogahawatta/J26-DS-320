"""Training-only Re-DID event slices. Keep held-out inference on original prefix inputs."""
from pathlib import Path
from zipfile import ZipFile
import cv2
import torch
import numpy as np
from src import delivery_train as d, audit_redid_pair_annotations as boxes
from src.foundation_io import sha256,write_json

ROOT=Path('outputs/bout_20261223')
sf=d.extra.sf


def slices(intervals, fps, count):
    # An overlapping or contiguous fight is never treated as a new onset.
    prior=-1
    for start,end in sorted(intervals):
        if start<0 or end<start or start>=count:
            raise ValueError('Bad interval')
        first=prior<0
        if first or (start-prior-1)/fps>=5:
            # Later bouts contribute a bounded pre-event history from this source only.
            prefix=[] if first else list(range(start-round(5*fps),start,max(1,round(.4*fps))))
            active=np.unique(np.linspace(start,min(end,start+int(fps),count-1),4,dtype=int)).tolist()
            yield dict(start=int(start),prefix=prefix,active=active,first=first)
        prior=max(prior,end)


def plan():
    meta=d.read(boxes.ROOT/'download.json')
    tb=d.read(boxes.TIMEBASES)['timebases']
    a=boxes.ROOT/'actions_bboxes.zip'
    if sha256(a)!=meta['annotation_sha256']:
        raise ValueError('Action file changed')
    train=set()
    for i in range(5):
        fold=torch.load(d.OUT/'crossing'/f'fold{i}.pt',weights_only=True)
        train.update(k for k in fold['train'] if k.startswith('pos_'))
    expected={k for split in d.read(d.OUT/'crossing/plan.json')['folds']
              for k in split[0] if k.startswith('pos_')}
    if train!=expected or len(train)!=22:
        raise ValueError('Unexpected training pool')
    groups={}
    with ZipFile(a) as archive:
        for row in meta['members']:
            k=Path(row['file']).stem
            if k not in train:
                continue
            fps=tb[k]['fps_numerator']/tb[k]['fps_denominator']
            intervals=[(int(s),int(e)) for s,e,_,act,_ in
                       boxes.rows(archive,'actions_annotations/'+k+'_act.txt',5) if act=='fight']
            bouts=list(slices(intervals,fps,tb[k]['frame_count']))
            if not bouts or bouts[0]['start']!=row['first_contact_frame']:
                raise ValueError('Onset disagreement')
            groups[k]=dict(fps=fps,digest=row['sha256'],bouts=bouts,intervals=len(intervals))
    return groups


def run():
    cv2.setNumThreads(1)
    groups=plan()
    write_json(ROOT/'plan.json',dict(training_only=True,groups=groups,script=sha256(__file__),
               model=sf.HASHES['vision'],manual=False,min_gap=5.))
    cfg=d.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    vision=sf.session('vision')
    checks={}
    for k,g in groups.items():
        ids=sorted({n for b in g['bouts'] for n in b['prefix']+b['active']})
        p=ROOT/(k+'.npz')
        if not p.exists():
            r=dict(key=k,digest=g['digest'],video=str(boxes.ROOT/(k+'.avi')),times=[v/g['fps'] for v in ids])
            x,idx,fps=sf.extract(r,vision,mean,std)
            if abs(fps-g['fps'])>1e-6 or list(idx)!=ids:
                raise ValueError('Timebase drift')
            with p.with_suffix('.tmp').open('wb') as h:
                np.savez(h,x=x,idx=idx,digest=g['digest'])
            p.with_suffix('.tmp').replace(p)
        with np.load(p,allow_pickle=False) as f:
            if list(f['idx'])!=ids or str(f['digest'])!=g['digest']:
                raise ValueError(k)
        checks[k]=sha256(p)
        print(k,len(g['bouts']),len(ids),flush=True)
    write_json(ROOT/'hashes.json',checks)


if __name__=='__main__':
    run()
