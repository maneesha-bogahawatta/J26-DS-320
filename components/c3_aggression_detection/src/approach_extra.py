"""Paired extra UBI validation exposure. No retraining or threshold updates."""
from pathlib import Path
import torch
import cv2
import numpy as np

from src import approach_inputs as det, approach_support as sup, actor_monitor as am
from src import direction_trial as dt, semantic_frames as sf, motion_check as mc
from src.foundation_io import sha256,write_json
from src.lock_splits import load_locked
from src.auto_annotate_precursors_v4 import SceneChangeGuard

OUT = det.OUT/'extra'
BUNDLES = [('fresh_frozen_controls_v1','inputs','embeddings'),
           ('temporal_frozen_v1','long_controls_inputs','long_controls_embeddings'),
           ('fresh_proxy_trial_v2','inputs','features'),('new_source_cpu_v1','inputs','features')]


def plan():
    val = {r['video_id']:r for r in load_locked(dt.b.P.LOCKED) if r['split']=='val' and r['video_id'].startswith('n_')}
    seen = {val[r['key']]['leakage_group'] for r in dt.raw.read(sf.ROOT/'frames.json') if r['key'] in val}
    _,state = dt.it.study.previous.load_model(dt.b.DEFAULT/'0'/'v1')
    rows,features = [],{}
    for folder,src,dst in BUNDLES:
        cs,d,e = dt.it.study.bundle(Path('outputs')/folder,src,dst)
        for c in cs:
            k = c['video_id']
            if k not in val or k in state['fit_ids']+state['dev_ids'] or val[k]['leakage_group'] in seen:
                continue
            meta = val[k]
            seen.add(meta['leakage_group'])
            if c['role'] not in ('external_evaluation','evaluation') or c['onset'] is not None or meta['intervals'].strip(' []'):
                raise ValueError('Not validation background '+k)
            if sha256(Path(meta['video']))!=meta['content_sha256']:
                raise ValueError('Video drift')
            i,x = dt.b.P.features_for(c,d,e,pose=False)
            features[k] = (c,i,torch.from_numpy(x).double(),dict(kind='weak_normal',contact_s=None,frame_interval_s=0.))
            rows.append(dict(key=k,video=meta['video'],digest=meta['content_sha256'],bundle=folder,
                             start=c['start'],end=c['end'],times=[r['t_s'] for r in c['records']]))
    if len(rows)!=29 or len(set(r['digest'] for r in rows))!=29:
        raise ValueError('Unexpected roster')
    return rows,features


def support(r,proposed,yolo):
    # The rise check needs only five seconds of preceding history. Use decision
    # frames within those windows, preserving continuity checks at cuts.
    if not proposed:
        return []
    times = np.array(r['times'])
    ids = [i for i,t in enumerate(times) if any(0<=w-t<=5 for w in proposed)]
    cap = cv2.VideoCapture(r['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    guard = SceneChangeGuard()
    try:
        frames = sf.frame_numbers(times,cap.get(5))
        segments,heights = [],[]
        pointer = 0
        for i in ids:
            while pointer<frames[i]:
                if not cap.grab():
                    raise ValueError('Truncated source')
                pointer+=1
            ok,image = cap.read()
            pointer+=1
            if not ok:
                raise ValueError('Decode failed')
            guard.update(image)
            heights.append(sup.salience(det.observe(yolo,image),image.shape[0]))
            segments.append(guard.cuts)
        v = sup.rise(heights,times[ids],segments)
        by_time = dict(zip(times[ids],v))
        accepted = []
        for t in proposed:
            if by_time[t]>0. and (not accepted or t-accepted[-1]>=5.-1e-9):
                accepted.append(t)
        return accepted
    finally:
        cap.release()


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    rows,features = plan()
    state = torch.load(mc.DEST/'fold0.pt',map_location='cpu',weights_only=True)
    keys = [r['key'] for r in rows]
    if set(keys)&set(state['refs']['train']+state['dev']):
        raise ValueError('Student overlap')
    write_json(OUT/'protocol.json',dict(fold=0,policy='rise',inputs=rows,code=sha256(__file__),
        previously_studied_controls=True,head=sha256(mc.DEST/'fold0.pt'),locked_test_used=False))
    v1 = {r['source']:r['warnings'] for r in dt.ir.v1(features,keys,0)}
    cfg = dt.raw.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    vision = sf.session('vision')
    yolo = det.detector()
    result = []
    for r in rows:
        key = r['key']
        p = OUT/(key+'.npz')
        if not p.exists():
            x,idx,fps = sf.extract(r,vision,mean,std)
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez(f,x=x,source=r['digest'],times=r['times'],model=sf.HASHES['vision'])
            p.with_suffix('.tmp').replace(p)
        with np.load(p,allow_pickle=False) as z:
            if (str(z['source'])!=r['digest'] or str(z['model'])!=sf.HASHES['vision']
                    or not np.array_equal(z['times'],r['times'])):
                raise ValueError('Feature drift')
            monitor=am.Monitor(state)
            warnings=[t for t,x in zip(r['times'],torch.from_numpy(z['x']),strict=True) if monitor.update(t,x)['warning']]
        proposed=sorted(set(v1[key]+warnings))
        gated=support(r,proposed,yolo)
        result.append(dict(source=key,V1=v1[key],actor=warnings,rise=gated,start=r['start'],end=r['end']))
        print(key,len(v1[key]),len(warnings),len(gated),flush=True)
    seconds=sum(r['end']-r['start'] for r in result)
    stats={}
    for name in ('V1','actor','rise'):
        count=sum(len(r[name]) for r in result)
        stats[name]=dict(count=count,seconds=seconds,per_hour=count*3600/seconds)
    print(stats)
    write_json(OUT/'results.json',dict(summary=stats,records=result))


if __name__=='__main__':
    run()
