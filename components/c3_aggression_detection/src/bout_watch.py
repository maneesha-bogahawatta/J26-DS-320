"""Exploratory forward-only confirmation of premature forecasts. Never backdate an alarm."""
import math
from src import bout_forecast as forecast, field_fusion
from src.foundation_io import write_csv,write_json,sha256

d=forecast.d
ROOT=forecast.ROOT/'watch'
MODES=('motion','appearance','either')


class Watch:
    def __init__(self,threshold):
        self.threshold=threshold
        self.last=None
        self.scene=None
        self.armed={}
        self.previous=set()
        self.cool=dict.fromkeys(MODES,-math.inf)

    def step(self,t,segment,motion,clip,margin,proposed):
        if self.last is not None and t<=self.last:
            raise ValueError('Clock')
        if self.scene!=segment or self.last is None or t-self.last>.5:
            self.armed.clear()
            self.previous.clear()
        self.last=t
        self.scene=segment
        active=set()
        if motion is not None and motion>self.threshold:
            active.add('motion')
        if clip>.5 and margin>0:
            active.add('appearance')
        rising=active-self.previous
        self.previous=active
        if rising:
            rising.add('either')
        alarms=[]
        for m in MODES:
            if m in self.armed and t-self.armed[m]>10:
                del self.armed[m]
            if m in self.armed and m in rising and t-self.cool[m]>=5-1e-9:
                alarms.append(m)
                self.cool[m]=t
                del self.armed[m]
            elif proposed and m not in self.armed and t-self.cool[m]>=5-1e-9:
                self.armed[m]=t
        return alarms


def run():
    a=forecast.ROOT/'results.json'
    b=field_fusion.ROOT/'events.json'
    write_json(ROOT/'plan.json',dict(teacher=sha256(a),sensors=sha256(b),script=sha256(__file__),
               primary='motion',duration=10,posthoc=True,delay=.2))
    sensors={r['key']:r for r in d.read(b)}
    rows=d.read(a)
    results=[]
    for r in rows:
        s=sensors[r['key']]
        if r['fold']!=s['fold'] or r['times']!=[v[0] for v in s['signals']]:
            raise ValueError(r['key'])
        cfg=d.read(field_fusion.ROOT/f"fold{r['fold']}.json")['head']
        w=Watch(cfg['field_level'])
        row={k:r[k] for k in ('key','seconds','contact','cohort','repeat')}
        row.update({m:[] for m in MODES})
        for obs in s['signals']:
            for m in w.step(*obs,obs[0] in r['repeat']):
                row[m].append(obs[0])
        results.append(row)
    pos=[r for r in results if r['cohort']=='fight']
    neg=[r for r in results if r['cohort'] in ('main','extra','fresh')]
    assert len(pos)==26 and len(neg)==68 and len({r['key'] for r in results})==113
    table=[]
    for m in MODES:
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        n=sum(len(r[m]) for r in neg)
        table.append(dict(mode=m,hits=sum(1<=v<=3 for v in leads),hits200=sum(1.2<=v<=3.2 for v in leads),
            premature=sum(v>3.2 for v in leads),late=sum(v<1.2 for v in leads),silent=26-len(leads),
            alarms=n,rate=n*3600/sum(r['seconds'] for r in neg),
            more19=sum(len(r[m]) for r in results if r['cohort']=='actor_only')))
        print(m,[(r['key'],round(r['contact']-r[m][0],3)) for r in pos if r[m]])
    write_json(ROOT/'events.json',results)
    write_csv(ROOT/'summary.csv',table)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
