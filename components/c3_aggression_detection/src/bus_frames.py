"""Offline Bus Violence clip inventory and sampled pose cache. No manual labels."""
import os, json, hashlib, zipfile, time
from pathlib import Path
import numpy as np
import cv2

D = Path('data/bus_violence_20261218')
OUT = Path('outputs/bus_20261218')
SIZE = 449264137
MD5 = 'e2cf7e55ac63b20bda485186249f4b60'
ARCH = D/'bus-violence.zip'


def archive():
    if ARCH.exists():
        if hashlib.file_digest(ARCH.open('rb'), 'md5').hexdigest()!=MD5:
            raise ValueError('Archive checksum')
        return zipfile.ZipFile(ARCH)
    # Local central directory from a range request. Check each member CRC.
    z = zipfile.ZipFile(D/'end.bin')
    shift = SIZE - (D/'end.bin').stat().st_size
    for e in z.infolist():
        e.header_offset += shift
        e._end_offset += shift
    z.fp.close()
    z.fp = (D/'bus.part').open('rb')
    return z


def decode(payload):
    path=OUT/'decode.mp4'
    path.write_bytes(payload)
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    fps=cap.get(cv2.CAP_PROP_FPS)
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames=[]
    try:
        for i in range(n):
            if not cap.grab():
                raise ValueError('Decode failed')
            if i%4==0:
                ok,im=cap.retrieve()
                if not ok:
                    raise ValueError('Decode failed')
                frames.append(im)
        if not n or fps<=0 or cap.grab():
            raise ValueError('Frame count mismatch')
    finally:
        cap.release()
    return frames,n,fps


def run():
    cache=OUT/'poses'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(OUT.resolve())
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model=YOLO('yolo11n-pose.pt')
    while True:
        with archive() as z:
            done=0
            for e in z.infolist():
                if not e.filename.endswith('.mp4'):
                    continue
                p=cache/(Path(e.filename).stem+'.npz')
                if not p.exists():
                    if z.fp.seek(0,2)<e._end_offset:
                        break
                    payload=z.read(e)
                    frames,n,fps=decode(payload)
                    result=model.predict(frames,device='cpu',imgsz=320,verbose=False,conf=.2,max_det=12)
                    pose=np.zeros((len(result),12,17,3),np.float32)
                    for j,r in enumerate(result):
                        points=r.keypoints.data.cpu().numpy()
                        pose[j,:len(points)]=points
                    with p.with_suffix('.tmp').open('wb') as f:
                        np.savez_compressed(f,pose=pose,n=n,fps=fps,crc=e.CRC,sha=hashlib.sha256(payload).hexdigest())
                    p.with_suffix('.tmp').replace(p)
                done+=1
                if done%100==0:
                    print(done,flush=True)
            if done==1400:
                return
        if not ARCH.exists():
            time.sleep(15)


if __name__=='__main__':
    run()
