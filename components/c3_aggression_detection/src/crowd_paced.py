"""Frozen, ordered single pass using one CPU player per held-out fold."""
import csv
from pathlib import Path
from collections import Counter
import cv2
from src import crowd_player as cp, fast_paced_cohort as prior
from src.foundation_io import sha256,write_csv,write_json
ROOT=cp.cc.ROOT/'paced'
read=prior.read


def audit(item,folder,expected):
    s=read(folder/'summary.json')
    if (s['video']!=item['digest'] or not s['first_only'] or not s['pace']
        or s['fold']!=item['fold'] or s['player']!=sha256(cp.__file__)
        or s['policy']!=sha256(cp.cc.__file__) or any(s[k]!=item[k] for k in ('actor','forecast'))):
        raise ValueError('Wrong recording or policy')
    with (folder/'timeline.csv').open(encoding='utf-8-sig') as h:
        trace=list(csv.DictReader(h))
    t=[float(x['t']) for x in trace]
    elapsed=[float(x['elapsed']) for x in trace]
    alerts=[j for j,x in enumerate(trace) if x['warning']=='True']
    c=item['contact']
    if (t[0]!=0 or s['decisions']!=len(trace) or len(alerts)!=len(s['warnings'])
        or any(not .39999<=b-a<=.6 for a,b in zip(t,t[1:]))
        or any(b<=a for a,b in zip(elapsed,elapsed[1:]))
        or any(a+1e-6<b for a,b in zip(elapsed,t))
        or (alerts and alerts!=[len(t)-1]) or (not alerts and t[-1]<c)):
        raise ValueError('Clock or coverage')
    frame=wall=None
    if alerts:
        frame,wall=t[-1],elapsed[-1]
        if frame!=s['warnings'][0]['t'] or wall!=s['warnings'][0]['elapsed']:
            raise ValueError('Inconsistent alert')
    prefix=frame if frame is not None and frame<c else None
    return dict(key=item['key'],fold=item['fold'],contact=c,frame=frame,delivery=wall,
              lead=None if wall is None else c-wall,match=prefix==next(iter(expected),None),
              status=prior.classify(c,wall),frame_status=prior.classify(c,frame),ticks=len(trace))


def main():
    cv2.setNumThreads(1)
    schedule=prior.schedule()
    expected={r['key']:r['crowd'] for r in read(cp.cc.ROOT/'results.json')}
    write_json(ROOT/'plan.json',dict(rows=schedule,code=sha256(__file__),policy=sha256(cp.cc.__file__),
        player=sha256(cp.__file__),posthoc=True,first_only=True,repeat=1,primary='elapsed lead 1 to 3 s'))
    rows=[]
    player=None
    for item in schedule:
        folder=ROOT/item['key']
        if not (folder/'summary.json').exists():
            if player is None or player.fold!=item['fold']:
                player=cp.Player(item['fold'])
            player.play(Path(item['video']),folder)
        row=audit(item,folder,expected[item['key']])
        rows.append(row)
        print('CHECK',row,flush=True)
    result=dict(total=len(rows),matches=sum(r['match'] for r in rows),
               delivery=dict(Counter(r['status'] for r in rows)),
               frame=dict(Counter(r['frame_status'] for r in rows)))
    write_csv(ROOT/'results.csv',rows)
    write_json(ROOT/'summary.json',result)
    print(result)


if __name__=='__main__':
    main()
