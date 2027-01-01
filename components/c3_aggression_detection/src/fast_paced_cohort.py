"""Fixed, single-pass CPU replay of the entire Re-DID development cohort."""
import csv
from collections import Counter
from pathlib import Path
import torch
from src import veto_monitor as vm, bout_monitor as bm, bout_union as u, audit_redid_pair_annotations as boxes
from src.foundation_io import sha256, write_csv, write_json

ROOT=u.ROOT/'paced26'
read=u.read


def classify(contact,elapsed):
    if elapsed is None or elapsed>=contact:
        return 'no_precontact'
    lead=contact-elapsed
    if lead>3:
        return 'premature'
    return 'late' if lead<1 else 'timely'


def schedule():
    data=read(u.ROOT/'results.json')
    sources={v['file'][:-4]:v for v in read(boxes.ROOT/'download.json')['members']}
    rates=read(boxes.TIMEBASES)['timebases']
    rows=[]
    for r in data:
        if r['cohort']!='fight':
            continue
        k,f=r['key'],r['fold']
        source=sources[k]
        contact=source['first_contact_frame']*rates[k]['fps_denominator']/rates[k]['fps_numerator']
        video=boxes.ROOT/source['file']
        if abs(contact-r['contact'])>1e-7 or sha256(video)!=source['sha256']:
            raise ValueError('Source or timebase mismatch '+k)
        forecast=bm.watch.forecast.ROOT/f'fold{f}.pt'
        state=torch.load(forecast,map_location='cpu',weights_only=True)
        if k in set(state['used'])|set(state['train'])|set(state['dev']):
            raise ValueError('Held out recording used to fit')
        rows.append(dict(key=k,fold=f,video=str(video),digest=source['sha256'],contact=contact,
            actor=sha256(vm.am.mc.DEST/f'fold{f}.pt'),forecast=sha256(forecast),
            expected=next(iter(r['fast_watch']),None)))
    if len(rows)!=26 or len({v['digest'] for v in rows})!=26:
        raise ValueError('Cohort mismatch')
    return rows


def score(row,folder):
    s=read(folder/'summary.json')
    if (not all(s[k] for k in ('fast_watch','first_only','actor_only','ahead','playback_paced'))
        or s['video']!=row['digest'] or s['fold']!=row['fold'] or s['threads']!=4
        or s['script']!=sha256(vm.__file__) or s['watch_script']!=sha256(bm.__file__)
        or s['actor_checkpoint']!=row['actor'] or s['forecast_checkpoint']!=row['forecast']):
        raise ValueError('Wrong experiment')
    with (folder/'timeline.csv').open(encoding='utf-8-sig') as stream:
        trace=list(csv.DictReader(stream))
    ticks=[float(x['t']) for x in trace]
    elapsed=[float(x['elapsed']) for x in trace]
    alarms=[i for i,x in enumerate(trace) if x['warning']=='True']
    if (len(trace)!=s['decisions'] or ticks[0]!=0 or len(alarms)!=len(s['warnings'])
        or (alarms and alarms!=[len(trace)-1]) or (not alarms and ticks[-1]<row['contact'])
        or any(not .39999<=b-a<=.6 for a,b in zip(ticks,ticks[1:]))
        or any(b<=a for a,b in zip(elapsed,elapsed[1:]))
        or any(w<t-1e-6 for w,t in zip(elapsed,ticks))):
        raise ValueError('Missing frames, inconsistent alarms or clock')
    t=wall=None
    if alarms:
        t,wall=ticks[-1],elapsed[-1]
        if t!=s['warnings'][0]['t'] or wall!=s['warnings'][0]['elapsed']:
            raise ValueError('Mismatched delivery')
    c=row['contact']
    prefix=t if t is not None and t<c else None
    return dict(key=row['key'],fold=row['fold'],contact=c,frame=t,delivery=wall,
                lead=None if wall is None else c-wall,match=prefix==row['expected'],
                frame_status=classify(c,t),status=classify(c,wall),decisions=len(trace))


def main():
    rows=schedule()
    write_json(ROOT/'plan.json',dict(rows=rows,monitor=sha256(vm.__file__),watch=sha256(bm.__file__),
        script=sha256(__file__),primary='first elapsed console warning, inclusive 1-3 seconds',
        threads=4,repeat=1,pace=True,development=True))
    results=[]
    for row in rows:
        folder=ROOT/row['key']
        if not (folder/'summary.json').exists():
            vm.run(Path(row['video']),folder,row['fold'],4,actor_only=True,pace=True,
                   ahead=True,fast_watch=True,first_only=True)
        result=score(row,folder)
        print('AUDIT',result,flush=True)
        results.append(result)
    write_csv(ROOT/'results.csv',results)
    summary=dict(count=len(results),delivered=dict(Counter(x['status'] for x in results)),
                 frame=dict(Counter(x['frame_status'] for x in results)),
                 matches=sum(x['match'] for x in results),
                 recall=sum(x['status']=='timely' for x in results)/len(results))
    write_json(ROOT/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    main()
