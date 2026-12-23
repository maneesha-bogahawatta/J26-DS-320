"""Independently replay each decoder sequentially and compare the exact model inputs."""
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from src.foundation_io import sha256,write_json,write_csv
from src.rgb_onset_features import clip_frame_indices

ROOT=Path('outputs/dyad_20261219/controls')


def check(stage,c):
    path=ROOT/str(stage)/'inputs/rgb'/(c['video_id']+'.npz')
    if sha256(path)!=c['rgb_sha256'] or sha256(c['video'])!=c['content_sha256']:
        raise ValueError('Input hash mismatch')
    stream=cv2.VideoCapture(c['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    fps=stream.get(5)
    n=int(stream.get(7))
    with np.load(path,allow_pickle=False) as z:
        indices,wins,offsets,raw=[z[k] for k in ('decision_indices','clip_frames','offsets','jpeg')]
    needed={}
    for i,w in zip(indices,wins,strict=True):
        record=c['records'][i]
        frames=clip_frame_indices(record['source_frame_number'],0,fps)
        if frames is None or abs(frames[-1]/fps-record['t_s'])>1e-6:
            raise ValueError('Clock mismatch')
        for source,saved in zip(frames,w,strict=True):
            if needed.setdefault(source,saved)!=saved:
                raise ValueError('Nonunique window')
    mismatches=[]
    count=0
    try:
        while True:
            ok,im=stream.read()
            if not ok:
                break
            if count in needed:
                i=needed[count]
                frame=cv2.resize(im,(171,128),interpolation=cv2.INTER_LINEAR)
                ok,jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok or not np.array_equal(jpeg.reshape(-1),raw[offsets[i]:offsets[i+1]]):
                    mismatches.append(count)
            count+=1
    finally:
        stream.release()
    return dict(source=c['video_id'],frames=count,expected=n,sampled=len(needed),mismatches=len(mismatches),
                first_difference=mismatches[:1],match=count==n and max(needed)<count and not mismatches)


def run():
    import os
    cv2.setNumThreads(1)
    results=[]
    for stage in range(3):
        cs=json.loads((ROOT/str(stage)/'inputs/benchmark.json').read_text())['contexts']
        for c in cs:
            print(c['video_id'],flush=True,file=sys.stderr)
            r=check(stage,c)
            results.append(r)
            print(r,flush=True)
    write_csv(ROOT/'integrity.csv',results)


if __name__=='__main__':
    run()
