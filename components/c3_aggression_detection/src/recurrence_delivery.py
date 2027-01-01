"""All 26 publisher-timed development recordings in a fixed pre-contact trial."""
import csv
import math
from collections import Counter
from pathlib import Path
import torch
import cv2
from src import recurrence_player as rp,fast_paced_cohort as prior
from src.foundation_io import sha256,write_csv,write_json

OUT=rp.rec.OUT/'delivery'
read=prior.read


def audit(item,player,folder):
    receipt=read(folder/'receipt.json')
    path=folder/'trace.csv'
    if (not receipt['limited'] or receipt['fold']!=item['fold'] or receipt['video']!=item['digest']
        or receipt['hashes']!=player.hashes or receipt['trace']!=sha256(path)
        or any(player.hashes[k]!=item[k] for k in ('actor','forecast')) or receipt['level']!=player.level):
        raise ValueError('Wrong recording or model')
    with path.open(encoding='utf-8-sig') as f:
        trace=list(csv.DictReader(f))
    t=[float(q['t']) for q in trace]
    wall=[float(q['elapsed']) for q in trace]
    if (t[0]!=0 or any(not .39999<=b-a<=.6 for a,b in zip(t,t[1:]))
        or any(not math.isfinite(a) or a<b for a,b in zip(wall,t))
        or any(a>=b for a,b in zip(wall,wall[1:])) or any(q['branch'] for q in trace[:-1])
        or t[-1]!=receipt['last']['t'] or wall[-1]!=receipt['last']['elapsed']
        or trace[-1]['branch']!=receipt['last']['branch']):
        raise ValueError('Timing or first alert')
    c=item['contact']
    if not trace[-1]['branch'] and t[-1]<c:
        raise ValueError('Truncated')
    frame=t[-1] if trace[-1]['branch'] and t[-1]<c else None
    elapsed=wall[-1] if frame is not None else None
    return dict(key=item['key'],fold=item['fold'],contact=c,ticks=len(trace),frame=frame,
       branch=trace[-1]['branch'] if frame is not None else '',elapsed=elapsed,
       lead=None if elapsed is None else c-elapsed,status=prior.classify(c,elapsed))


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    schedule=prior.schedule()
    expected={r['key']:next(iter(r['motion_only_guard']),None)
              for r in read(rp.rec.OUT/'events.json') if r['contact'] is not None}
    write_json(OUT/'plan.json',dict(schedule=schedule,expected=expected,code=sha256(__file__),
        player=sha256(rp.__file__),primary='elapsed after combined decision',repeat=1,exploratory=True))
    rows=[]
    player=None
    for r in schedule:
        if player is None or player.fold!=r['fold']:
            player=rp.Player(r['fold'])
        k=r['key']
        folder=OUT/k
        if not (folder/'receipt.json').exists():
            player.play(Path(r['video']),folder,stop=lambda t:t>=r['contact'])
        row=audit(r,player,folder)
        row['match']=row['frame']==expected[k]
        print(k,row['status'],row['lead'],row['match'],flush=True)
        rows.append(row)
    results=dict(status=dict(Counter(r['status'] for r in rows)),matches=sum(r['match'] for r in rows))
    write_csv(OUT/'results.csv',rows)
    write_json(OUT/'summary.json',results)
    print(results)


if __name__=='__main__':
    run()
