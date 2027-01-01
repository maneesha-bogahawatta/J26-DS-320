"""Paced contrast delivery on upstream positives, with checked upstream silent traces."""
import csv
from collections import Counter
from pathlib import Path
import torch
import cv2
from src import contrast_player as c, crowd_paced as d
from src.foundation_io import sha256,write_json,write_csv

ROOT=c.n.OUT/'delivery'
read=d.read


def audit(item,folder):
    info=read(folder/'receipt.json')
    path=folder/'trace.csv'
    if (info['video']!=item['digest'] or info['trace']!=sha256(path)
        or info['code']!=sha256(c.__file__) or info['phase']!=sha256(c.pp.__file__)
        or not info['paced'] or not info['limited']
        or info['contrast']!=sha256(c.n.OUT/("fold%d.json"%item['fold']))
        or any(info[k]!=item[k] for k in ('actor','forecast','fold'))):
        raise ValueError('Replay identity')
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    ticks=[float(r['t']) for r in rows]
    clock=[float(r['elapsed']) for r in rows]
    if (ticks[0]!=0 or any(not .39999<=b-a<=.6 for a,b in zip(ticks,ticks[1:]))
        or any(a>=b for a,b in zip(clock,clock[1:]))
        or any(a+1e-6<b for a,b in zip(clock,ticks))
        or any(r['warning']=='True' for r in rows[:-1])):
        raise ValueError('Clock or first warning mismatch')
    if rows[-1]['warning']=='True':
        return ticks[-1],clock[-1]
    if ticks[-1]<item['contact']:
        raise ValueError('Incomplete observation')
    return None,None


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    schedule=d.prior.schedule()
    base={r['key']:r['base'] for r in read(c.pc.OUT/'recount.json')['rows']}
    write_json(ROOT/'plan.json',dict(schedule=schedule,code=sha256(__file__),player=sha256(c.__file__),
        primary='first console delivery, 1-3s before contact',selection='replay all upstream positives'))
    rows=[]
    player=None
    for item in schedule:
        k,fold,contact=item['key'],item['fold'],item['contact']
        old=d.audit(item,d.ROOT/k,base[k])
        if not old['match']:
            raise ValueError('Upstream mismatch '+k)
        frame=elapsed=None
        if base[k]:
            folder=ROOT/k
            if not (folder/'receipt.json').exists():
                if player is None or player.fold!=fold:
                    player=c.cp.Player(fold)
                c.play(player,Path(item['video']),folder,stop=lambda t:t>=contact)
            frame,elapsed=audit(item,folder)
        row=dict(key=k,fold=fold,replayed=bool(base[k]),contact=contact,frame=frame,elapsed=elapsed,
                 lead=None if elapsed is None else contact-elapsed,status=d.prior.classify(contact,elapsed))
        rows.append(row)
        print(k,row['status'],row['lead'],flush=True)
    write_csv(ROOT/'results.csv',rows)
    result=dict(counts=dict(Counter(r['status'] for r in rows)),replayed=sum(r['replayed'] for r in rows))
    write_json(ROOT/'summary.json',result)
    print(result)


if __name__=='__main__':
    main()
