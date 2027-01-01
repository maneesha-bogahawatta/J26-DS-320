"""Experimental streaming CLIP replay. No contact times, person boxes or video labels."""
import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src import actor_student as student, semantic_frames as sf, motion_check as mc
from src.actor_teacher import encode
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.predict_advanced import CausalDecision
from src.teacher_replay import relative
from src.interval_transfer import raw


class Monitor:
    def __init__(self, state):
        if state['vision'] != sf.HASHES['vision']:
            raise ValueError('Wrong image encoder')
        self.head = state['heads']['contrast']
        self.refs = state['refs']
        self.history = deque(maxlen=13)
        self.policy = CausalDecision((self.head['level'],1.000001))
        self.last = None
        self.segment = None

    def update(self, t, code, segment=0):
        if self.last is not None and (t-self.last>1 or segment!=self.segment):
            self.history.clear()
        if code.shape!=(512,) or not torch.isfinite(code).all():
            raise ValueError('Bad image feature')
        self.history.append(code.double())
        x = torch.stack(list(self.history))
        v = student.project(x,self.head['axis'],True)[-1]
        delta = relative(F.normalize(x))[-1:]
        margin = mc.u.context_score(delta,self.refs['positive'],self.refs['negative']).item()
        _,smoothed,proposed = self.policy.update(t,(v,0.),True,segment,None)
        self.last,self.segment = t,segment
        return dict(time_s=t,score=v,smoothed=float(smoothed[0]),motion_margin=margin,
                    proposal=bool(proposed),warning=bool(proposed and margin>0),segment=segment)


def video_stream(path):
    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps = cap.get(5)
        if not cap.isOpened() or not np.isfinite(fps) or fps<5:
            raise ValueError('Need a readable constant-rate video >=5 fps')
        guard = SceneChangeGuard()
        last, sample, index = -1., 0., 0
        while cap.grab():
            t = index/fps
            index += 1
            if t+1e-9 < sample:
                continue
            while sample <= t+1e-9:
                sample += 1/15
            ok,frame = cap.retrieve()
            if not ok:
                raise ValueError('Decode error')
            guard.update(frame)
            if t-last >= .4-1e-8:
                last = t
                yield t, frame, guard.cuts
        if index<1 or index+1 < cap.get(7):
            raise ValueError('Incomplete video')
    finally:
        cap.release()


def replay(path,fold,out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    checkpoint = mc.DEST/f'fold{fold}.pt'
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    monitor = Monitor(state)
    cfg = raw.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    session = sf.session('vision')
    start = time.perf_counter()
    rows = []
    for t,frame,segment in video_stream(path):
        code = torch.from_numpy(encode(frame,session,mean,std))
        row = monitor.update(t,code,segment)
        rows.append(row)
        if row['warning']:
            print('Research candidate at %.3f s. Review required.' % t, flush=True)
    seconds = time.perf_counter()-start
    result = dict(research_only=True,calibrated=False,fold=fold,checkpoint=sf.sha256(checkpoint),
                  input_sha256=sf.sha256(path),elapsed_without_startup_s=seconds,
                  warnings=[r['time_s'] for r in rows if r['warning']],records=rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    sf.write_json(out,result)
    print(len(rows),'decisions,',len(result['warnings']),'candidates,',round(seconds,3),'CPU replay seconds')
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('video',type=Path)
    parser.add_argument('--fold',type=int,choices=range(5),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    replay(args.video,args.fold,args.out)
