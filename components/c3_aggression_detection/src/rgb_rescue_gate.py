"""Secondary replay. Require a prior forecast, then a missing-pair RGB alert."""
from pathlib import Path
import json
from src.foundation_io import write_json,write_csv,sha256

OUT=Path('outputs/rgb_rescue_20261225')


def gated(clock,forecasts,rescue,base):
    armed=prev=None
    result=[]
    for t,scene,*_ in clock:
        if prev is not None and t<=prev[0]:
            raise ValueError('Clock')
        if prev is None or scene!=prev[1] or t-prev[0]>.5 or (armed is not None and t-armed>10):
            armed=None
        prev=t,scene
        if t in base or (armed is not None and t in rescue):
            if not result or t-result[-1]>=5-1e-9:
                result.append(t)
            armed=None
        elif t in forecasts and armed is None:
            armed=t
    return result


def run():
    paths=[OUT/'events.json',Path('outputs/bout_20261223/forecast/results.json'),
           Path('outputs/field_20261223/fusion/events.json')]
    rows,heads,features=[{r['key']:r for r in json.loads(p.read_text())} for p in paths]
    result=[]
    for k,r in rows.items():
        h=heads[k]
        f=features[k]
        if h['fold']!=r['fold'] or f['fold']!=r['fold'] or h['times']!=[x[0] for x in f['signals']]:
            raise ValueError(k)
        if not set(r['crowd']+r['contrast']+r['shifted']+h['repeat'])<=set(h['times']):
            raise ValueError('Unknown event')
        item=dict(key=k,seconds=r['seconds'],contact=r['contact'],base=r['crowd'])
        for name in ('contrast','shifted'):
            for merge in (True,False):
                item[name+('_union' if merge else '')]=gated(f['signals'],h['repeat'],r[name],r['crowd'] if merge else [])
        result.append(item)
    summary=[]
    for name in ('base','contrast','contrast_union','shifted','shifted_union'):
        pos=[r for r in result if r['contact'] is not None]
        neg=[r for r in result if r['contact'] is None]
        leads=[r['contact']-r[name][0] for r in pos if r[name]]
        count=sum(len(r[name]) for r in neg)
        summary.append(dict(name=name,hits=sum(1<=x<=3 for x in leads),early=sum(x>3 for x in leads),
                       late=sum(x<1 for x in leads),silent=len(pos)-len(leads),alarms=count,
                       rate=count*3600/sum(r['seconds'] for r in neg)))
    write_json(OUT/'gate.json',dict(inputs=[sha256(p) for p in paths],code=sha256(__file__),events=result))
    write_csv(OUT/'gate.csv',summary)
    print((OUT/'gate.csv').read_text())


if __name__=='__main__':
    run()
