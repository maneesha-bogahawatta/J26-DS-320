"""Standalone CPU prototype. Receive video frames only, emit research candidates."""
import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src import approach_forecast as trial, approach_inputs as inputs
from src import actor_teacher, actor_monitor, semantic_frames as sf
from src.approach_geometry import Geometry
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.predict_advanced import CausalDecision
from src.foundation_io import sha256,write_json


class Stream:
    """Keep only observed geometry and the latest 13 semantic embeddings."""

    def __init__(self,checkpoint):
        self.learned = checkpoint
        self.policy = CausalDecision((checkpoint['level'],1.000001))
        self.tracker = Geometry()
        self.history = deque(maxlen=13)
        self.last = self.segment = None

    def update(self,t,segment,detections,code):
        if self.last is not None:
            if t<=self.last:
                raise ValueError('Invalid timestamp')
            if t-self.last>1. or segment!=self.segment:
                self.history.clear()
        m = self.learned
        if code.shape!=(512,) or not torch.isfinite(code).all():
            raise ValueError('Missing image embedding')
        g = torch.from_numpy(self.tracker.step(t,segment,detections))
        self.history.append(F.normalize(code.double(),dim=0))
        self.last,self.segment = t,segment
        s = trial.innovations(torch.stack(list(self.history)),m['axes'])[-1:]
        x = trial.combine(s,g[None],m['mode'])
        v = ((x-m['centre'])@m['beta']+m['bias']).sigmoid().item()
        _,smooth,alarm = self.policy.update(t,(v,0.),True,segment,None)
        return dict(time_s=float(t),score=v,smoothed=float(smooth[0]),candidate=bool(alarm),
                    geometry=dict(zip(trial.geometry.COLUMNS,g.tolist())))


def run(path,fold,out,mode='joint'):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    checkpoint = trial.OUT/f'{mode}{fold}.pt'
    cfg = trial.raw.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    stream = Stream(torch.load(checkpoint,map_location='cpu',weights_only=True))
    detector = inputs.detector()
    encoder = sf.session('vision')
    guard = SceneChangeGuard()
    start = time.perf_counter()
    rows = []
    for t,frame,_ in actor_monitor.video_stream(path):
        tic = time.perf_counter()
        guard.update(frame)
        det = inputs.observe(detector,frame)
        code = torch.from_numpy(actor_teacher.encode(frame,encoder,mean,std))
        row = stream.update(t,guard.cuts,det,code)
        row['compute_s'] = time.perf_counter()-tic
        rows.append(row)
        if row['candidate']:
            print('Review candidate at %.3f seconds' % t,flush=True)
    result = dict(research_only=True,calibrated=False,checkpoint=sha256(checkpoint),
                  elapsed_s=time.perf_counter()-start,source=sha256(path),mode=mode,fold=fold,
                  warnings=[r['time_s'] for r in rows if r['candidate']],records=rows)
    write_json(out,result)
    print(len(rows),'decisions',len(result['warnings']),'candidates')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video',type=Path)
    parser.add_argument('--fold',type=int,choices=range(5),required=True)
    parser.add_argument('--mode',choices=trial.MODES,default='joint')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.video,args.fold,args.out,args.mode)
