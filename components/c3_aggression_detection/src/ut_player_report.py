"""Check paced replay receipts and separate decision time from delivery time."""
from collections import Counter
import math
from statistics import median
from src import ut_player_trial as trial
from src import interaction_views
from src.foundation_io import read_csv,sha256,write_csv,write_json

read,OUT=trial.read,trial.OUT


def outcome(start,when):
    if when is None:
        return 'silent'
    lead=start-when
    if lead<=0:
        return 'after_start'
    return 'late' if lead<1 else 'premature' if lead>3 else 'timely'


def detail(r,trace,level):
    clock=trial.ticks(r['fps'],r['end'])
    times=[float(x['t']) for x in trace]
    elapsed=[float(x['elapsed']) for x in trace]
    if not times or times!=clock[:len(times)] or any(not math.isfinite(e) or e<t-.001 for t,e in zip(times,elapsed)):
        raise ValueError('Invalid replay timing')
    if any(b<a for a,b in zip(elapsed,elapsed[1:])):
        raise ValueError('Time reversal')
    branch=trace[-1]['branch']
    if any(x['branch'] for x in trace[:-1]) or (not branch and len(times)!=len(clock)):
        raise ValueError('Incomplete first-warning trace')
    t=times[-1] if branch else None
    e=elapsed[-1] if branch else None
    c=r['onset']
    row=dict(key=r['key'],start=c,decisions=len(times),branch=branch,frame=t,delivery=e,
             median_lag=median([y-x for x,y in zip(times,elapsed)]),last_frame=times[-1])
    if c is None:
        return row
    window=[v for v in trace if outcome(c,float(v['t']))=='timely']
    scores=[float(v['score']) for v in window if v['score']]
    row.update(frame_outcome=outcome(c,t),delivery_outcome=outcome(c,e),
               frame_lead=c-t if branch else None,delivery_lead=c-e if branch else None,
               sampled=len(window),delivered_in_window=sum(outcome(c,float(v['elapsed']))=='timely' for v in window),
               motion_samples=len(scores),motion_above=sum(z>level for z in scores),
               motion_peak=max(scores,default=None),novel=sum(v['novel']=='True' for v in window),
               contrast_margins=sum(bool(v['margin']) for v in window))
    return row


def run():
    plan=read(OUT/'plan.json')
    reference=trial.ut.ROOT/'comparison.json'
    if (plan['reference']!=sha256(reference) or plan['code']!=sha256(trial.__file__) or
        plan['sources']!=trial.roster() or plan['fold']!=0):
        raise ValueError('Plan drift')
    v1=read(reference)
    baseline={r['source']:r for r in v1['rows'] if r['model']=='V1'}
    activities=interaction_views.workbook()
    rows=[]
    for r in plan['sources']:
        p=OUT/r['key']
        receipt=read(p/'receipt.json')
        if (receipt['fold']!=0 or receipt['hashes']!=plan['hashes'] or receipt['video']!=r['digest']
            or receipt['trace']!=sha256(p/'trace.csv')):
            raise ValueError('Invalid player receipt')
        trace=read_csv(p/'trace.csv')
        row=detail(r,trace,receipt['level'])
        if r['onset'] is not None:
            times=baseline[r['key']]['warnings']
            row['v1']=outcome(r['onset'],times[0] if times else None)
            acts=[a for a in activities if a['key']==r['key']]
            first=min(a['start'] for a in acts if a['action'] in (2,4,5))
            if r['onset']!=first/r['fps']:
                raise ValueError('Activity onset changed')
            window=[round(float(v['t'])*r['fps']) for v in trace if outcome(r['onset'],float(v['t']))=='timely']
            row['social_overlap']=sum(any(a['action'] in (0,1,3) and a['start']<=n<=a['end']
                                          for a in acts) for n in window)
        rows.append(row)
    pos=[r for r in rows if r['start'] is not None]
    neg=[r for r in rows if r['start'] is None]
    if len(pos)!=20 or len(neg)!=3:
        raise ValueError('Population drift')
    seconds=sum(r['end'] for r in plan['sources'] if r['onset'] is None)
    fired=sum(bool(r['branch']) for r in neg)
    result=dict(status={k:dict(Counter(r[k] for r in pos)) for k in ('v1','frame_outcome','delivery_outcome')},
                controls_triggered=fired,control_seconds=seconds,
                control_rate_if_complete=0.0 if fired==0 else None,
                v1_control_rate=v1['summary']['V1']['control_fah'],
                decisions=sum(r['decisions'] for r in rows),
                targets={k:sum(r[k] for r in pos) for k in ('sampled','delivered_in_window','motion_samples',
                        'motion_above','novel','contrast_margins')},
                clips_with_timely_frame_and_delivery=sum(r['delivered_in_window']>0 for r in pos),
                overlap_clips=sum(r['social_overlap']>0 for r in pos),
                overlap_samples=sum(r['social_overlap'] for r in pos),
                median_clip_median_lag=median(r['median_lag'] for r in pos),
                evaluator=sha256(__file__),plan=sha256(OUT/'plan.json'))
    write_csv(OUT/'outcomes.csv',rows)
    write_json(OUT/'results.json',result)
    print(result)


if __name__=='__main__':
    run()
