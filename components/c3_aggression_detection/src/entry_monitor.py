"""Research-only recorded-video monitor. Run from Component 03 with an isolated local encoder."""
import argparse
import json
import time
import subprocess
import sys
from collections import deque
from pathlib import Path
import cv2
import torch
import numpy as np
from src import entry_challenge as ec
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.rgb_onset_features import clip_frame_indices
from src.foundation_io import sha256,write_json,write_csv


class Encoder:
    def __init__(self,threads=4,int8=False):
        command=[sys.executable,'-B',str(Path(__file__).with_name('entry_encoder.py')),'--threads',str(threads)]
        if int8:
            command.append('--int8')
        self.proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.width=int.from_bytes(self.proc.stdout.read(4),'little')
        if self.width!=768:
            self.close()
            raise RuntimeError('V-JEPA encoder initialization failed')

    def send(self,images):
        if images.shape!=(8,128,171,3) or images.dtype!=np.uint8:
            raise ValueError('Bad eight-frame window')
        self.proc.stdin.write(images.tobytes())
        self.proc.stdin.flush()

    def receive(self):
        data=self.proc.stdout.read(self.width*4)
        if len(data)!=self.width*4:
            raise RuntimeError('Encoder stopped before the end of the recording')
        return np.frombuffer(data,dtype='<f4').copy()

    def close(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


def small(frame):
    rgb=cv2.resize(frame,(171,128),interpolation=cv2.INTER_LINEAR)
    ok,buf=cv2.imencode('.jpg',rgb,[cv2.IMWRITE_JPEG_QUALITY,95])
    if not ok:
        raise ValueError('JPEG conversion failed')
    return cv2.cvtColor(cv2.imdecode(buf,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


def frames(path, on_frame=None):
    # The study samples pose at 15 Hz and makes its next decision at least 0.4 s later.
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps=cap.get(5)
        total=int(cap.get(7))
        if not cap.isOpened() or not 8<=fps<=240 or total<=0:
            raise ValueError('Require a decodable constant-rate recording between 8 and 240 FPS')
        guard=SceneChangeGuard()
        next_pose=first=index=0
        last=-np.inf
        recent=deque(maxlen=int(np.ceil(fps))+2)
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            t=index/fps
            if on_frame is not None:
                on_frame(index,fps,frame)
            recent.append((index,cv2.resize(frame,(171,128),interpolation=cv2.INTER_LINEAR)))
            if t+1e-9>=next_pose:
                while next_pose<=t+1e-9:
                    next_pose+=1./15.
                if guard.update(frame):
                    first=index
                if t-last>=.4-1e-8:
                    last=t
                    numbers=clip_frame_indices(index,first,fps)
                    bank=dict(recent)
                    clip=None if numbers is None else np.stack([small(bank[i]) for i in numbers])
                    yield dict(t=t,frame=index,segment=guard.cuts,raw=frame,clip=clip)
            index+=1
        if index!=total:
            raise ValueError(f'Partial decode {index}/{total}')
    finally:
        cap.release()


def stream(path,model,state,yolo,encoder):
    policy=ec.Predictor(model,state)
    gate=ec.Entry()
    # The person-visibility gate uses only the decision cadence, matching the study.
    scene=SceneChangeGuard()
    start=previous=time.monotonic()
    for step in frames(path):
        t,im=step['t'],step['raw']
        if step['clip'] is not None:
            encoder.send(step['clip'])
        scene.update(im)
        obs=ec.det.observe(yolo,im)
        vector=None if step['clip'] is None else encoder.receive()
        result=policy.update(t,vector,step['segment'])
        visible=ec.support.salience(obs,im.shape[0])
        emitted,reason=gate.step(t,scene.cuts,visible,result['candidate'])
        now=time.monotonic()
        yield dict(**result,source_frame=step['frame'],segment=step['segment'],visibility=visible,
                   detections=len(obs),warning=emitted,reason=reason,elapsed_s=now-start,step_s=now-previous)
        previous=now


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.out.exists():
        raise FileExistsError('Choose a new run folder')
    digest=sha256(args.video)
    model,state=ec.head(args.fold)
    # Do not silently run a locked UBI test file through a development script.
    if any(r['content_sha256']==digest and r['split']=='test' for r in ec.ctl.cpu.p.load_locked(ec.ctl.cpu.p.LOCKED)):
        raise ValueError('Locked test recording excluded')
    yolo=ec.det.detector()
    torch.set_num_threads(2)
    rows=[]
    with Encoder(args.threads,args.int8) as encoder:
        for r in stream(args.video,model,state,yolo,encoder):
            rows.append(r)
            if r['warning']:
                print(f"RESEARCH WARNING at {r['t']:.3f}s of recorded video. Operator review required.",flush=True)
    if not rows:
        raise ValueError('No decisions')
    alerts=[r['t'] for r in rows if r['warning']]
    raw=[r['t'] for r in rows if r['candidate']]
    result=dict(research_only=True,operational_alerts=False,verified_precursor=False,video_hash=digest,
                fold=args.fold,experimental_int8=args.int8,script=sha256(__file__),
                checkpoint=sha256(ec.ir.b.DEFAULT/str(args.fold)/'v1/experimental_head.pt'),
                decisions=len(rows),scored=sum(r['score'] is not None for r in rows),
                proposals=raw,warnings=alerts,elapsed_s=rows[-1]['elapsed_s'],last_video_time=rows[-1]['t'],
                interpretation='Recorded video. This run cannot establish safety or predict a confirmed assault.')
    write_csv(args.out/'timeline.csv',rows)
    write_json(args.out/'summary.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(5),default=0)
    p.add_argument('--threads',type=int,choices=range(1,9),default=4)
    p.add_argument('--int8',action='store_true',help='Experimental speed check. Changes numeric precision.')
    run(p.parse_args())
