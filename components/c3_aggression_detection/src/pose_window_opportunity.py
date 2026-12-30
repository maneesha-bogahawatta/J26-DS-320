"""Retrospective diagnostic of which matched pairs precede the frozen first alert."""
import numpy as np
from src import pose_resolution_review as review
from src.foundation_io import read_csv,write_csv,write_json,sha256

OUT,read,rec=review.OUT,review.read,review.rec


def eligible(t,delay,start,alerts):
    if delay<0 or not np.isfinite([t,delay,start]).all():
        raise ValueError('Invalid timing')
    finish=t+delay
    return 1<=start-finish<=3 and (not alerts or finish<alerts[0])


def run():
    hashes=read(OUT/'hashes.json')
    head=review.audit.dr.model()
    levels=read(review.audit.dr.ROOT/'levels.json')
    summary=read(OUT/'results.json')
    if summary['script']!=sha256(review.__file__):
        raise ValueError('Audit drift')
    audit={(r['key'],int(r['size']),float(r['t'])):r for r in read_csv(OUT/'pairs.csv')}
    events={r['key']:r for r in read(rec.OUT/'events.json') if r['contact'] is not None}
    table=[]
    for source in read(review.det.sf.ROOT/'frames.json'):
        k=source['key']
        if k not in events:
            continue
        ev=events[k]
        original=review.det.OUT/(k+'.npz')
        new=OUT/(k+'.npz')
        if sha256(new)!=hashes[k]:
            raise ValueError('Pose changed')
        cutoff=levels[str(ev['fold'])]['two_stage']['level']
        sl=review.pilot.target_slice(source)
        with np.load(original) as z,np.load(new) as v:
            if str(v['source'])!=sha256(original):
                raise ValueError('Baseline drift')
            t,s=z['times'][sl],z['segment'][sl]
            for size,frames in [(640,review.frames(z,sl,t,s)),(1280,review.frames(v,slice(None),t,s))]:
                trace=review.audit.dr.dm.trace(frames,head)
                values=[]
                for j,(time,signals) in enumerate(trace):
                    if (k,size,time) not in audit:
                        continue
                    matched=audit[k,size,time]['selected']=='True'
                    free=eligible(time,0,ev['contact'],ev['motion_only_guard'])
                    possible=eligible(time,float(v['elapsed'][j]),ev['contact'],ev['motion_only_guard'])
                    values.append((matched,free,possible,signals['two_stage'][0],ev['contact']-time))
                if not values:
                    raise ValueError('Empty window')
                table.append(dict(key=k,size=size,ticks=len(values),selected=sum(a for a,*_ in values),
                    matched_before=sum(a and b for a,b,*_ in values),
                    detection_only_budget=sum(a and c for a,b,c,_,_ in values) if size==1280 else None,
                    earliest_lead=max((lead for a,b,_,_,lead in values if a and b),default=None),
                    peak=max(x[3] for x in values),cutoff=cutoff,
                    above=sum(x[3]>cutoff for x in values)))
    if len(table)!=52 or sum(r['ticks'] for r in table)!=254:
        raise ValueError('Roster changed')
    write_csv(OUT/'opportunity.csv',table)
    results={}
    for size in (640,1280):
        subset=[r for r in table if r['size']==size]
        results[str(size)]={name:[int(sum(r[name] for r in subset)),int(sum(r[name]>0 for r in subset))]
            for name in ['selected','matched_before','above']+(['detection_only_budget'] if size==1280 else [])}
        results[str(size)]['peak']=max(r['peak'] for r in subset)
    write_json(OUT/'opportunity.json',dict(results=results,code=sha256(__file__)))
    print(results)


if __name__=='__main__':
    run()
