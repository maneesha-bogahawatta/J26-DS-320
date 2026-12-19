"""Observation cache at the existing CPU study's exact decision timestamps."""
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src import semantic_frames as sf
from src.foundation_io import sha256,write_json
from src.interval_transfer import raw

OUT = Path('outputs/approach_20261219')
WEIGHT = Path('yolo11n-pose.pt')
SHA = '869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0'
PARAMS = dict(imgsz=640,conf=.12,iou=.65,max_det=20,device='cpu',verbose=False,rect=True)


def sources():
    base = raw.read(sf.ROOT/'frames.json')
    if base != sf.sources():
        raise ValueError('Comparison roster changed')
    extra = []
    for group in ('1','2','controls'):
        meta = raw.read(Path('outputs/ut_transfer_20261218')/group/'inputs/benchmark.json')
        for c in meta['contexts']:
            key = c['video_id']
            extra.append(dict(key=key,digest=c['source_sha256'],video=str(Path('data/ut_interaction_20261218')/(key+'.avi')),
                              role='proxy' if group!='controls' else 'walk',times=[r['t_s'] for r in c['records']],
                              start=c['start'],end=c['end']))
    if len(base+extra)!=108 or len(set(r['digest'] for r in base+extra))!=108:
        raise ValueError('Unexpected cohort')
    return base+extra


def detector():
    if sha256(WEIGHT)!=SHA:
        raise ValueError('Weights drift')
    os.environ['YOLO_CONFIG_DIR']=str(OUT.resolve())
    os.environ['YOLO_OFFLINE']='true'
    from ultralytics import YOLO
    model = YOLO(str(WEIGHT))
    model.fuse(verbose=False)
    torch.set_num_threads(4)
    return model


def observe(model,frame):
    r = model.predict(frame,**PARAMS)[0]
    boxes = r.boxes.data.cpu().numpy()[:,:5]
    points = r.keypoints.data.cpu().numpy().reshape(len(boxes),51)
    return np.column_stack([boxes,points])


def extract(r,model):
    from src.auto_annotate_precursors_v4 import SceneChangeGuard
    if sha256(Path(r['video']))!=r['digest'] or max(r['times'])>=r['end']:
        raise ValueError('Video changed '+r['key'])
    cap = cv2.VideoCapture(r['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps = cap.get(5)
        indices = sf.frame_numbers(r['times'],fps)
        segment = SceneChangeGuard()
        cuts,obs,offsets = [],[],[0]
        pointer = 0
        if indices[0]>0:
            pointer = int(indices[0])
            if not cap.set(1,pointer) or abs(cap.get(1)-pointer)>.01:
                raise ValueError('Failed seek')
        for idx in indices:
            while pointer<idx:
                if not cap.grab():
                    raise ValueError('Truncated video')
                pointer+=1
            ok,frame = cap.read()
            if not ok:
                raise ValueError('Failed to decode')
            pointer+=1
            segment.update(frame)
            cuts.append(segment.cuts)
            boxes = observe(model,frame)
            obs.append(boxes)
            offsets.append(offsets[-1]+len(boxes))
        return dict(observed=np.concatenate(obs),offsets=offsets,segment=cuts,wh=frame.shape[:2][::-1],
                    times=r['times'],idx=indices,fps=fps,digest=r['digest'],weights=SHA)
    finally:
        cap.release()


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = sources()
    plan = dict(script=sha256(Path(__file__)),sources=rows,detector=PARAMS,weight=SHA)
    write_json(OUT/'sources.json',plan)
    model = detector()
    start = time.monotonic()
    hashes = {}
    for i,r in enumerate(rows):
        key = r['key']
        path = OUT/(key+'.npz')
        if not path.exists():
            data = extract(r,model)
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez(f,**data)
            path.with_suffix('.tmp').replace(path)
        hashes[key] = sha256(path)
        print(i+1,key,len(r['times']),round(time.monotonic()-start,1),flush=True)
    write_json(OUT/'hashes.json',hashes)


if __name__=='__main__':
    run()
