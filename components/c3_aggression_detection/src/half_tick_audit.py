"""Audit shifted event completeness, reproducibility and late delivery sensitivity."""
import cv2
from src import shifted_recurrence as h
from src.foundation_io import sha256,write_json,write_csv


def agree(a,b):
    # Report only at the later timestamp, never at the first observation.
    return h.s.rec.merge([max(x,y) for x in a for y in b if abs(x-y)<=1.+1e-9])


def summarize(rows,policy,delay):
    fights=[r for r in rows if r['contact'] is not None]
    controls=[r for r in rows if r['contact'] is None]
    states=[]
    for r in fights:
        times=r[policy]
        states.append(h.cohort.classify(r['contact'],times[0]+delay if times else None))
    n=sum(len(r[policy]) for r in controls)
    hours=sum(r['seconds'] for r in controls)/3600
    return dict(policy=policy,delay=delay,timely=states.count('timely'),premature=states.count('premature'),
                late=states.count('late'),no_precontact=states.count('no_precontact'),alarms=n,rate=n/hours)


def run():
    plan=h.read(h.OUT/'plan.json')
    if plan['code']!=sha256(h.__file__) or plan['sampler']!=sha256(h.shift.__file__):
        raise ValueError('Code changed')
    rows=h.read(h.OUT/'results.json')
    source={r['key']:r for r in plan['roster']}
    original={r['key']:r for r in h.read(h.s.rec.OUT/'events.json') if r['assigned']}
    if len(rows)!=94 or len({r['key'] for r in rows})!=94 or sum(r['contact'] is not None for r in rows)!=26:
        raise ValueError('Population')
    cases=[]
    ticks=[0,0]
    for r in rows:
        k=r['key']
        item=source[k]
        info=h.read(h.OUT/(k+'.json'))
        trace=info['trace']
        if (info['digest']!=item['digest'] or r['fold']!=item['fold'] or original[k]['fold']!=item['fold']
            or r['original']!=original[k]['motion_only_guard'] or r['contact']!=item.get('contact')
            or r['seconds']!=item.get('seconds')):
            raise ValueError('Recording identity')
        if r['contact'] is not None:
            cap=cv2.VideoCapture(item['video'])
            expected=h.check.clock(cap.get(5),item['contact'])
            cap.release()
            ticks[0]+=len(trace)
        else:
            expected=[n/item['fps'] for n,use in h.pc.indices(item) if use]
            ticks[1]+=len(trace)
        if expected!=[v['t'] for v in trace]:
            raise ValueError('Missing samples')
        if h.summarize(trace)!=r['shifted'] or h.s.rec.merge(r['original'],r['shifted'])!=r['earliest']:
            raise ValueError('Alarm drift')
        r['agreement']=agree(r['original'],r['shifted'])
        def first(mode):
            if not r[mode]:
                return None
            return r['contact']-r[mode][0] if r['contact'] is not None else r[mode][0]
        if r['contact'] is not None:
            cases.append(dict(key=k,fold=r['fold'],**{m:first(m) for m in ('original','shifted','earliest','agreement')}))
    paired=sum(all(r[m] is not None and 1<=r[m]<=3 for m in ('original','shifted')) for r in cases)
    table=[summarize(rows,m,d) for d in (0.,.2,.4) for m in ('original','shifted','earliest','agreement')]
    write_csv(h.OUT/'leads.csv',cases)
    write_csv(h.OUT/'latency.csv',table)
    write_json(h.OUT/'audit.json',dict(paired=paired,ticks=ticks,script=sha256(__file__)))
    print(paired,ticks,table[:4])


if __name__=='__main__':
    run()
