"""Paced external first-warning comparison against the archived UT reference."""
import csv
import json
from pathlib import Path
from collections import Counter
import torch
import cv2
from src import single_pass_player as sp, ut_external as ut
from src.foundation_io import sha256,write_json

OUT=Path('outputs/ut_player_20261226')
read=lambda p:json.loads(p.read_text())


def ticks(fps,end):
    import math
    if not 8<=fps<=240 or not math.isfinite(end) or end<=0:
        raise ValueError('Bad clock')
    schedule=[]
    next_pose=0
    for i in range(math.ceil(fps*end)):
        t=i/fps
        if t>=end:
            break
        if t+1e-9>=next_pose:
            while next_pose<=t+1e-9:
                next_pose+=1/15
            if not schedule or t-schedule[-1]>=.4-1e-8:
                schedule.append(t)
    return schedule


def roster():
    ref=read(ut.ROOT/'comparison.json')
    if ref['labels']!=sha256(ut.D/'labels.xls'):
        raise ValueError('Timing file changed')
    old={r['source']:r for r in ref['rows'] if r['model']=='V1'}
    entries=[]
    for group in ('1','2','controls'):
        for c in read(ut.ROOT/group/'inputs/benchmark.json')['contexts']:
            k=c['video_id']
            path=ut.D/(k+'.avi')
            cap=cv2.VideoCapture(str(path))
            fps,n=cap.get(5),cap.get(7)
            cap.release()
            digest=sha256(path)
            onset=None if group=='controls' else old[k]['action_s']
            if digest!=c['source_sha256'] or fps!=(25 if group=='controls' else c['fps']) or (onset or n/fps)!=c['end']:
                raise ValueError(('Source drift',k))
            entries.append(dict(key=k,digest=digest,fps=fps,onset=onset,end=onset or n/fps))
    if len(entries)!=23 or len({r['digest'] for r in entries})!=23 or len(old)!=20:
        raise ValueError('Roster')
    if abs(sum(r['end'] for r in entries if not r['onset'])-ref['summary']['V1']['walk_seconds'])>1e-5:
        raise ValueError('Control duration')
    return entries


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sources=roster()
    player=sp.Player(0)
    write_json(OUT/'plan.json',dict(sources=sources,fold=0,hashes=player.hashes,
               reference=sha256(ut.ROOT/'comparison.json'),code=sha256(__file__),endpoint='activity start proxy'))
    for r in sources:
        k=r['key']
        folder=OUT/k
        last=ticks(r['fps'],r['end'])[-1]
        if not (folder/'receipt.json').exists():
            print(k,last,flush=True)
            player.play(ut.D/(k+'.avi'),folder,stop=lambda t:t>=last)
        receipt=read(folder/'receipt.json')
        if (receipt['video']!=r['digest'] or receipt['hashes']!=player.hashes or
            receipt['trace']!=sha256(folder/'trace.csv') or receipt['fold']!=0):
            raise ValueError('Receipt drift')
        with (folder/'trace.csv').open() as file:
            actual=[float(row['t']) for row in csv.DictReader(file)]
        if actual!=ticks(r['fps'],r['end'])[:len(actual)] or (not receipt['last']['branch'] and actual[-1]!=last):
            raise ValueError('Incomplete coverage')


if __name__=='__main__':
    run()
