"""Single measured replay pass, first alarm only. Retain all 26 recordings."""
import csv
from collections import Counter
from pathlib import Path
from src import overlap_monitor as monitor, overlap_trial as trial, fast_paced_cohort as prior
from src.foundation_io import sha256,write_csv,write_json

ROOT=trial.ROOT/'paced'
read=prior.read


def main():
    schedule=prior.schedule()
    expected={x['key']:x['overlap'] for x in read(trial.ROOT/'results.json')}
    write_json(ROOT/'plan.json',dict(rows=schedule,code=sha256(__file__),posthoc=True,
                script=sha256(monitor.__file__),gate=sha256(monitor.om.__file__),
                rule='first elapsed alarm only; all 26; one pass; 1-3 inclusive'))
    rows=[]
    for item in schedule:
        key=item['key']
        folder=ROOT/key
        if not (folder/'summary.json').exists():
            monitor.run(Path(item['video']),item['fold'],folder)
        s=read(folder/'summary.json')
        if (s['video']!=item['digest'] or not s['first_only'] or not s['pace']
                or s['fold']!=item['fold'] or s['script']!=sha256(monitor.__file__)
                or s['policy']!=sha256(monitor.om.__file__)
                or any(s[k]!=item[k] for k in ('actor','forecast'))):
            raise ValueError('Experiment drift')
        with (folder/'timeline.csv').open(encoding='utf-8-sig') as f:
            seq=list(csv.DictReader(f))
        ts=[float(x['t']) for x in seq]
        times=[float(x['elapsed']) for x in seq]
        alerts=[i for i,x in enumerate(seq) if x['warning']=='True']
        contact=item['contact']
        if (ts[0]!=0 or len(seq)!=s['decisions'] or len(alerts)!=len(s['warnings'])
                or any(not .39999<=b-a<=.6 for a,b in zip(ts,ts[1:]))
                or any(b<=a for a,b in zip(times,times[1:]))
                or any(a+1e-6<b for a,b in zip(times,ts))
                or (alerts and alerts!=[len(seq)-1]) or (not alerts and ts[-1]<contact)):
            raise ValueError('Invalid clock or coverage')
        t=wall=None
        if alerts:
            t,wall=ts[-1],times[-1]
            if t!=s['warnings'][0]['t'] or wall!=s['warnings'][0]['elapsed']:
                raise ValueError('Inconsistent time')
        prefix=t if t is not None and t<contact else None
        row=dict(key=key,contact=contact,frame=t,delivered=wall,
                 lead=None if wall is None else contact-wall,match=prefix==next(iter(expected[key]),None),
                 frame_status=prior.classify(contact,t),status=prior.classify(contact,wall),
                 recovered=bool(alerts and s['warnings'][0]['rescued']))
        rows.append(row)
        print('CHECK',row,flush=True)
    result=dict(n=len(rows),matches=sum(x['match'] for x in rows),
                measured=dict(Counter(x['status'] for x in rows)),
                frame=dict(Counter(x['frame_status'] for x in rows)))
    write_csv(ROOT/'results.csv',rows)
    write_json(ROOT/'summary.json',result)
    print(result)


if __name__=='__main__':
    main()
