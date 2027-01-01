"""Build separate local inputs from original UBI media without pretrained artifacts."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from src.foundation_io import write_json, sha256
from src.lock_splits import load_locked

ROOT = Path('outputs/raw_trial_cpu_v1')
LOCK = Path('data/foundation/v1/ubi_locked.csv')
REFERENCE = Path('outputs/crossfit_cpu_v1/comparison.json')


def order(key):
    return hashlib.sha256(('c3-scratch-01:'+key).encode()).hexdigest()


def roster():
    ref = json.loads(REFERENCE.read_text())['V1']['UBI']['records']
    periods = {r['source']:(r['start_s'],r['end_s']) for r in ref}
    rows = load_locked(LOCK)
    groups = {}
    result = []
    for row in rows:
        key,group = row['video_id'],row['leakage_group']
        if row['split']=='test':
            continue
        onset = min((a for a,_ in json.loads(row['intervals'])),default=None)
        duration = float(row['duration_s'])
        if row['split']=='val':
            if key not in periods:
                continue
            role = 'eval'
            start,end = periods[key]
        elif row['split']=='train':
            role = 'dev' if int(order(group),16)%4==0 else 'fit'
            if onset is None:
                if not key.startswith('n_'):
                    continue
                length = min(duration, 16. if role=='dev' else 8.)
                start = (duration-length)*.5
                end = start+length
            else:
                if onset<3:
                    continue
                start,end = max(0.,onset-14),min(duration,onset+1.)
        else:
            raise ValueError('Invalid role')
        if groups.setdefault(group,role)!=role or end>duration+.001:
            raise ValueError('Invalid source split or clock')
        result.append(dict(key=key,group=group,role=role,video=row['video'],start=start,
                           end=end,onset=onset,digest=row['content_sha256']))
    if {r['key'] for r in result if r['role']=='eval'}!=set(periods):
        raise ValueError('Unpaired validation roster')
    return sorted(result,key=lambda r:({'fit':0,'dev':1,'eval':2}[r['role']],r['key']))


def extract(r):
    path = ROOT/'samples'/(r['key']+'.npz')
    if path.exists():
        return sha256(path)
    cap = cv2.VideoCapture(r['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps<5:
            raise ValueError(r['key'])
        start = int(np.ceil(r['start']*fps-1e-6))
        idx = start+np.floor(np.arange(0,r['end']-r['start'],.2)*fps+1e-6).astype(int)
        idx = idx[idx/fps<r['end']]
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
            raise ValueError('Seek failure '+r['key'])
        frames = []
        for i in range(start,int(idx[-1])+1):
            if not cap.grab():
                raise ValueError('Incomplete source '+r['key'])
            if i==idx[len(frames)]:
                ok,image = cap.retrieve()
                if not ok:
                    raise ValueError(r['key'])
                frames.append(cv2.cvtColor(cv2.resize(image,(80,48),interpolation=cv2.INTER_LINEAR),
                                             cv2.COLOR_BGR2GRAY))
        with path.open('xb') as stream:
            np.savez(stream,frames=np.stack(frames),seconds=idx/fps)
        return sha256(path)
    finally:
        cap.release()


if __name__=='__main__':
    cv2.setNumThreads(1)
    rows = roster()
    (ROOT/'samples').mkdir(parents=True,exist_ok=True)
    write_json(ROOT/'plan.json',dict(rows=rows,locked=sha256(LOCK),reference=sha256(REFERENCE)))
    hashes = {}
    for role in ('fit','dev','eval'):
        part = [r for r in rows if r['role']==role]
        print(role,len(part),sum(r['onset'] is not None for r in part),flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for r,digest in zip(part,pool.map(extract,part),strict=True):
                hashes[r['key']] = digest
                if len(hashes)%100==0:
                    print(len(hashes),flush=True)
        write_json(ROOT/(role+'.json'),{r['key']:hashes[r['key']] for r in part})
