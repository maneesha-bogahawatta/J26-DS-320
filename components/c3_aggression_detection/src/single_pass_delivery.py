"""Paired one-pass replay. Preserve timing failures and all discrepancies."""
from collections import Counter
from pathlib import Path
import csv
import cv2
import numpy as np
import torch
from src import recurrence_delivery as d,single_pass_player as single
from src.foundation_io import sha256,write_json,write_csv

OUT=d.OUT.parent/'single_pass'


def trace(folder):
    with (folder/'trace.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def compare(old,new):
    same=0
    latency=[]
    for a,b in zip(old,new):
        if all(a[k]==b[k] for k in a if k!='elapsed'):
            same+=1
        latency.append(float(b['elapsed'])-float(b['t']))
    return dict(same=same,exact=same==len(old)==len(new),ahead=sum(r['ahead']=='True' for r in new),
                median=float(np.median(latency)),p95=float(np.quantile(latency,.95)),worst=max(latency))


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    schedule=d.prior.schedule()
    plan=d.read(d.OUT/'plan.json')
    if plan['schedule']!=schedule or plan['player']!=sha256(d.rp.__file__) or plan['code']!=sha256(d.__file__):
        raise ValueError('Reference drift')
    write_json(OUT/'plan.json',dict(schedule=schedule,code=sha256(__file__),player=sha256(single.__file__),
         reference=sha256(d.OUT/'plan.json'),repeats=1,metric='combined elapsed delivery',exploratory=True))
    player=None
    results=[]
    for item in schedule:
        k=item['key']
        if player is None or player.fold!=item['fold']:
            player=single.Player(item['fold'])
        previous=d.OUT/k
        old=d.read(previous/'receipt.json')
        if (old['trace']!=sha256(previous/'trace.csv') or old['video']!=item['digest']
            or old['hashes']!={k:v for k,v in player.hashes.items() if k!='single_pass'}):
            raise ValueError('Reference mismatch')
        folder=OUT/k
        if not (folder/'receipt.json').exists():
            player.play(Path(item['video']),folder,stop=lambda t:t>=item['contact'])
        row=d.audit(item,player,folder)
        row.update(compare(trace(previous),trace(folder)))
        row['match']=row['frame']==plan['expected'][k]
        results.append(row)
        print(k,row['status'],row['lead'],row['exact'],round(row['p95'],3),flush=True)
    write_csv(OUT/'results.csv',results)
    summary=dict(status=dict(Counter(r['status'] for r in results)),
        matched=sum(r['match'] for r in results),exact=sum(r['exact'] for r in results),
        ticks=sum(r['ticks'] for r in results),same=sum(r['same'] for r in results),
        ahead=sum(r['ahead'] for r in results))
    write_json(OUT/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    main()
