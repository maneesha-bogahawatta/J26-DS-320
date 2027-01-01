"""Causal pre-trigger corroboration on offset RGB observations. No new alarm source."""
from pathlib import Path
import math
import cv2
import torch
import numpy as np
from src import field_cache as fc, crowd_confirmation as cc, actor_monitor as am
from src.foundation_io import sha256,write_json,write_csv

OUT=Path('outputs/phase_confirm_20261225')


def schedule(times,t,fps):
    # Anchor each lookback to the actual primary decision, even at 29 fps.
    if not math.isfinite(fps) or fps<8 or t not in times:
        raise ValueError('Invalid clock')
    prior=[u for u in times if u<=t]
    if any(b<=a for a,b in zip(prior,prior[1:])):
        raise ValueError('Unordered samples')
    points=[u-.2 for u in prior if u-.2>=prior[0]]
    if not points:
        return []
    ids=am.sf.frame_numbers(points,fps)
    if ids[-1]/fps>=t:
        raise ValueError('Noncausal')
    return ids.tolist()


def verify(player,source,t):
    path=source['video']
    if sha256(path)!=source['digest']:
        raise ValueError('Source drift')
    cap=cv2.VideoCapture(path)
    fps=cap.get(5)
    cap.release()
    ids=schedule(source['times'],t,fps)
    model,mean,std,state=player
    monitor=am.Monitor(state)
    scene=fc.SceneChangeGuard()
    trace=[]
    for n,frame in fc.view.frames(path,ids):
        scene.update(frame)
        x=am.encode(frame,model,mean,std)
        row=monitor.update(n/fps,torch.from_numpy(x),scene.cuts)
        trace.append(dict(frame=n,t=n/fps,appearance=row['smoothed'],margin=row['motion_margin'],scene=scene.cuts))
    if not ids or ids!=[v['frame'] for v in trace]:
        raise ValueError('Incomplete verification')
    return trace


def support(row):
    return row['appearance']>.5 and row['margin']>0


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    roster=cc.ROOT/'results.json'
    rows=[r for r in cc.read(roster) if r['cohort'] in ('fight','main','extra','fresh')]
    folds={r['key']:r['fold'] for r in cc.read(cc.trial.ROOT/'results.json')}
    sources=fc.sources()
    if len(rows)!=94 or len({sources[r['key']]['digest'] for r in rows})!=94:
        raise ValueError('Population drift')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),base=sha256(roster),offset=.2,
        primary='appearance > .5 and margin > 0',ablation='appearance alone',clock='original candidate frame',
        conditional=True,exploratory=True))
    model=am.sf.session('vision')
    cfg=cc.read(am.sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+a],dtype=np.float32) for a in ('mean','std')]
    audit=[]
    events=[]
    for r in rows:
        k=r['key']
        fold=folds[k]
        path=am.mc.DEST/f'fold{fold}.pt'
        state=torch.load(path,weights_only=True,map_location='cpu')
        if k in state['refs']['train']+state['dev']:
            raise ValueError('Seen recording')
        item=dict(key=k,fold=fold,seconds=r['seconds'],contact=r['contact'],base=r['crowd'],appearance=[],confirmed=[])
        for t in r['crowd']:
            trace=verify((model,mean,std,state),sources[k],t)
            write_json(OUT/(k+'.json'),dict(digest=sources[k]['digest'],actor=sha256(path),trace=trace))
            end=trace[-1]
            audit.append(dict(key=k,candidate=t,**end,support=support(end)))
            if end['appearance']>.5:
                item['appearance'].append(t)
            if support(end):
                item['confirmed'].append(t)
            print(k,len(trace),flush=True)
        events.append(item)
    pos=[e for e in events if e['contact'] is not None]
    neg=[e for e in events if e['contact'] is None]
    if (len(pos),len(neg))!=(26,68):
        raise ValueError('Population')
    table=[]
    for m in ('base','appearance','confirmed'):
        leads=[e['contact']-e[m][0] for e in pos if e[m]]
        n=sum(len(e[m]) for e in neg)
        table.append(dict(policy=m,hits=sum(1<=v<=3 for v in leads),early=sum(v>3 for v in leads),
            late=sum(v<1 for v in leads),silent=26-len(leads),alarms=n,rate=n*3600/sum(e['seconds'] for e in neg)))
    write_csv(OUT/'audit.csv',audit)
    write_csv(OUT/'summary.csv',table)
    write_json(OUT/'events.json',events)
    print(table)


if __name__=='__main__':
    run()
