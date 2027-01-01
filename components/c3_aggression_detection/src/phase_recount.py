"""Join unchanged and deferred alarms. Require a continuous raw replay for any rejection."""
import csv
from src import phase_confirm as pc
from src.foundation_io import write_csv,write_json,sha256


def run():
    src=pc.OUT/'events.json'
    rows=pc.cc.read(src)
    with (pc.OUT/'selected.csv').open() as stream:
        paced={r['key']:r for r in csv.DictReader(stream)}
    for r in rows:
        alarms=r['confirmed'][:]
        if r['base']!=alarms:
            k=r['key']
            if k not in paced or len(r['base'])!=1 or alarms:
                raise ValueError('Need full delayed replay')
            a=paced[k]
            if a['frame']:
                t=float(a['frame'])
                if not r['base'][0]<t<=r['base'][0]+5:
                    raise ValueError('Invalid delayed warning')
                alarms.append(t)
        r['delayed']=alarms
        if r['key'] in paced and [float(paced[r['key']]['frame'])]!=alarms:
            raise ValueError('Replay mismatch')
    pos=[r for r in rows if r['contact'] is not None]
    neg=[r for r in rows if r['contact'] is None]
    if len(pos)!=26 or len(neg)!=68:
        raise ValueError('Roster')
    stats=[]
    for m in ('base','confirmed','delayed'):
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        count=sum(len(r[m]) for r in neg)
        stats.append(dict(policy=m,hits=sum(1<=v<=3 for v in leads),early=sum(v>3 for v in leads),
             late=sum(v<1 for v in leads),silent=len(pos)-len(leads),alarms=count,
             rate=count*3600/sum(r['seconds'] for r in neg)))
    write_json(pc.OUT/'recount.json',dict(reference=sha256(src),selected=sha256(pc.OUT/'selected.csv'),rows=rows))
    write_csv(pc.OUT/'comparison.csv',stats)
    print(stats)


if __name__=='__main__':
    run()
