"""Separate exploratory clip-level annotation inventory. No event time inference."""
import csv
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path('outputs/clip_catalog_cpu_v1')
BASE = Path('data/dataset')


def inventory():
    for name,folder in [('RWF','RWF-2000'),('RLVS','Real Life Violence Dataset')]:
        for path in sorted((BASE/folder).rglob('*')):
            if path.suffix.lower() not in ('.avi','.mp4'):
                continue
            group = path.stem.rsplit('_',1)[0] if name=='RWF' else path.stem
            yield dict(dataset=name,file=str(path),group=group,split=path.parent.parent.name if name=='RWF' else 'group_cv',
                       weak=int(path.parent.name in ('Fight','Violence')))
    with open('data/foundation/v1/ubi_locked.csv',encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['split'] in ('train','val'):
                yield dict(dataset='UBI',file=row['video'],group=row['leakage_group'],split=row['split'],
                           weak=int(bool(json.loads(row['intervals']))))


def sample(row):
    cap = cv2.VideoCapture(row['file'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or n<8:
            raise ValueError('unreadable')
        frames = []
        for k in np.linspace(.1,.9,3):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(k*(n-2)))
            for _ in range(2):
                ok,im = cap.read()
                if not ok:
                    raise ValueError('decode')
                frames.append(cv2.resize(im,(24,16),interpolation=cv2.INTER_LINEAR))
        z = np.stack(frames).astype(np.float32)/255
        motion = np.abs(z[1::2]-z[::2])
        features = np.concatenate([z.mean(0).ravel(),motion.mean(0).ravel(),
                                   np.quantile(motion,[.5,.8,.95,.99,1]).ravel()])
        return dict(**row,sample_hash=hashlib.sha256(z.tobytes()).hexdigest(),x=features.tolist())
    except (ValueError,cv2.error) as err:
        return dict(**row,error=str(err)[:120])
    finally:
        cap.release()


def clip_scores(features,truth,train,selected):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    z = torch.from_numpy(features)
    center = z[train].mean(0)
    z = ((z-center)/z[train].std(0,correction=0).clamp_min(.01)).clamp(-5.,5.)
    targets = torch.from_numpy(truth[train]).float()
    model = torch.nn.Sequential(torch.nn.Linear(z.shape[1],32),torch.nn.ReLU(),
                                torch.nn.Dropout(.3),torch.nn.Linear(32,1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(z[train]).flatten(),targets)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model.eval()(z[selected]).flatten().sigmoid().tolist()


def annotate(rows):
    valid = [r for r in rows if 'x' in r]
    for dataset in ('RWF','RLVS','UBI'):
        subset = [r for r in valid if r['dataset']==dataset]
        features = np.array([r['x'] for r in subset],np.float32)
        truth = np.array([r['weak'] for r in subset],np.int32)
        fold = np.array([int(hashlib.sha256(r['group'].encode()).hexdigest(),16)%5
                         if r['split']!='val' else 5 for r in subset])
        for k in np.unique(fold):
            selected = np.where(fold==k)[0]
            forbidden = {subset[i][key] for i in selected for key in ('sample_hash','group')}
            train = [i for i,r in enumerate(subset) if fold[i]!=5 and
                     r['sample_hash'] not in forbidden and r['group'] not in forbidden]
            for i,score in zip(selected,clip_scores(features,truth,train,selected),strict=True):
                subset[i].update(fold=int(k),clip_score=score,provisional_clip=int(score>.5) if score!=.5 else None)
    for r in rows:
        r.pop('x',None)
        r.update(human_verified=False,preincident_label=None)
    with (ROOT/'annotations.json').open('x') as stream:
        json.dump(rows,stream,indent=1,allow_nan=False)
    print(Counter((r['dataset'],r['split'],'error' in r) for r in rows))


if __name__=='__main__':
    cv2.setNumThreads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    cache = ROOT/'samples.jsonl'
    roster = list(inventory())
    done = [json.loads(line) for line in cache.read_text().splitlines()] if cache.exists() else []
    if [r['file'] for r in done]!=[r['file'] for r in roster[:len(done)]]:
        raise ValueError('Inventory changed')
    with ThreadPoolExecutor(max_workers=2) as pool,cache.open('a') as f:
        for row in pool.map(sample,roster[len(done):]):
            print(json.dumps(row),file=f,flush=True)
            done.append(row)
            if len(done)%500==0:
                print(len(done),len(roster),flush=True)
    annotate(done)
