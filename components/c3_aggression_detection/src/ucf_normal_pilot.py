"""Offline normal-only UCF research pilot, using the published anomaly split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import cv2
import torch
from torch import nn
from src import raw_trial_inputs as source, raw_trial_cpu as raw
from src.xd_comparison_audit import verify

DATA=Path('data/ucf_pilot_20261217')
SEEDS=(103,211,307)


def roster():
    candidates=raw.read(DATA/'pilot.json')
    hashes=raw.read(DATA/'hashes.json')
    splits={part:{Path(s.strip()).name for s in (DATA/f'Anomaly_{part}.txt').read_text().splitlines()}
            for part in ('Train','Test')}
    labels={s[0]:s[1:] for line in next(DATA.glob('Temporal*.txt')).read_text().splitlines() if (s:=line.split())}
    seen=set()
    rows=[]
    excluded=[]
    for r in candidates:
        name=r['name']
        role=r['role']
        if role not in ('fit','dev','eval') or Path(r['path']).name!=name:
            raise ValueError(name)
        if (name in splits['Train'])!=(role!='eval') or (name in splits['Test'])!=(role=='eval'):
            raise ValueError('Split mismatch')
        if r['frame'] is not None:
            if role!='eval' or labels[name][:2]!=['Fighting',str(r['frame'])]:
                raise ValueError('Annotation conflict')
        elif not name.startswith('Normal_Videos') or (role=='eval' and labels[name][0]!='Normal'):
            raise ValueError('Unexpected class')
        path=DATA/name
        digest=raw.sha256(path)
        if digest!=hashes[r['path']] or digest in seen:
            raise ValueError('Duplicate or corrupt file '+name)
        seen.add(digest)
        cap=cv2.VideoCapture(str(path))
        fps,n=cap.get(cv2.CAP_PROP_FPS),cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if not 5<=fps<=120 or n<8:
            raise ValueError('Invalid video '+name)
        onset=None if r['frame'] is None else r['frame']/fps
        if onset is not None and onset<3:
            excluded.append(dict(name=name,seconds=onset,reason='less than three seconds'))
            continue
        if onset is not None and onset>=n/fps:
            raise ValueError('Outside video')
        rows.append(dict(key=path.stem,role=role,video=str(path),digest=digest,fps=fps,
                         start=0.,end=n/fps if onset is None else onset,onset=onset))
    if len(seen)!=44 or [sum(r['role']==s for r in rows) for s in ('fit','dev','eval')]!=[12,7,24]:
        raise ValueError('Incomplete cohort')
    return rows,excluded


def prepare(out,rows,role):
    subset=[r for r in rows if r['role']==role]
    old_source,old_raw=source.ROOT,raw.ROOT
    try:
        source.ROOT=raw.ROOT=out
        with ThreadPoolExecutor(3) as pool:
            hashes=dict(zip([r['key'] for r in subset],pool.map(source.extract,subset),strict=True))
        raw.write_json(out/(role+'.json'),hashes)
        data=raw.load(rows,role)
        for r in subset:
            data[1][r['key']].update(kind='ucf_segment_proxy' if r['onset'] is not None else 'ucf_normal',
                                     frame_interval_s=1/r['fps'])
        return data
    finally:
        source.ROOT,raw.ROOT=old_source,old_raw


def matrix(data):
    return torch.log1p(100*torch.cat(list(data[2].values())).flatten(1))


def network(width):
    return nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,8),nn.SiLU(),
                         nn.Linear(8,48),nn.SiLU(),nn.Linear(48,width))


def fit(data):
    if any(r['contact_s'] is not None or r['kind']!='ucf_normal' for r in data[1].values()):
        raise ValueError('Only normal training data allowed')
    x=matrix(data)
    center=x.mean(0)
    scale=x.std(0).clamp_min(.001)
    x=(x-center)/scale
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=network(x.shape[1])
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
        for _ in range(350):
            batch=x[torch.randint(len(x),(128,))]
            loss=nn.functional.smooth_l1_loss(model(batch+.1*torch.randn_like(batch)),batch)
            if not torch.isfinite(loss):
                raise ValueError('Invalid fit')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        states.append(model.state_dict())
    return dict(states=states,center=center,scale=scale)


@torch.inference_mode()
def predict(model,data):
    x=(matrix(data)-model['center'])/model['scale']
    errors=[]
    for state in model['states']:
        net=network(x.shape[1])
        net.load_state_dict(state)
        errors.append((net.eval()(x)-x).square().mean(1))
    score=torch.stack(errors).mean(0)
    if not torch.isfinite(score).all():
        raise ValueError('Invalid prediction')
    return [v.tolist() for v in (score/(.1+score)).split([len(x) for x in data[2].values()])]


def run(out):
    rows,excluded=roster()
    (out/'samples').mkdir(parents=True,exist_ok=False)
    raw.write_json(out/'roster.json',dict(rows=rows,excluded=excluded))
    model=fit(prepare(out,rows,'fit'))
    dev=prepare(out,rows,'dev')
    scores=predict(model,dev)
    for i in range(1,101):
        summary,_=raw.replay(dev[0],scores,dev[1],i/100,scene_identity=True)
        if summary['negative_false_alarms']==0:
            break
    model['level']=i/100
    with (out/'model.pt').open('xb') as f:
        torch.save(model,f)
    raw.write_json(out/'freeze.json',dict(seeds=SEEDS,fit_normal=12,dev_normal=7,
        dev_hours=summary['negative_hours'],sha=raw.sha256(out/'model.pt'),source=raw.read(DATA/'files.json')['sha']))
    print('Training completed',flush=True)
    test=prepare(out,rows,'eval')
    saved=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
    stats,records=raw.evaluate(test,predict(saved,test),saved['level'])
    for r in records:
        r['proxy_time_s']=r.pop('contact_s')
    check=verify(records,{r['key']:r for r in rows if r['role']=='eval'})
    for field in ('events','timely','control_seconds','per_hour','false_alarms'):
        if not math.isclose(stats[field],check[field]):
            raise ValueError('Inconsistent results')
    raw.write_json(out/'results.json',dict(summary=stats,records=records,check=check,
                   verified_contact=False,manual_annotations_added=False))
    print(stats,check,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('outputs/ucf_normal_20261217'))
    torch.set_num_threads(2)
    run(parser.parse_args().out)
