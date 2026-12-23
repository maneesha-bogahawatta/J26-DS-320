"""Diagnostic follow-up on signal order. Alarms use the later observation's clock."""
from collections import deque
import math
from src import field_fusion as f
from src.foundation_io import sha256,write_csv,write_json

ROOT=f.ROOT/'order'
MODES=('motion_then_appearance','appearance_then_motion','either_order')


class Order:
    def __init__(self,level):
        self.level=level
        self.history=deque()
        self.last=dict.fromkeys(MODES,-math.inf)
        self.clock=None
        self.scene=None

    def step(self,t,seg,m,a,g):
        if self.clock is not None and t<=self.clock:
            raise ValueError('Clock')
        if self.scene!=seg or self.clock is None or t-self.clock>.5 or m is None:
            self.history.clear()
        self.clock,self.scene=t,seg
        if m is None:
            return []
        while self.history and t-self.history[0][0]>1.2+1e-9:
            self.history.popleft()
        motion=m>self.level
        appearance=a>.5 and g>0
        # Require the second sensor to turn on after the first, excluding sustained coincidence.
        active=[]
        if self.history:
            _,prev_m,prev_a=self.history[-1]
            if appearance and not prev_a and any(x[1] for x in self.history):
                active.append(MODES[0])
            if motion and not prev_m and any(x[2] for x in self.history):
                active.append(MODES[1])
        if active:
            active.append(MODES[2])
        self.history.append((t,motion,appearance))
        emitted=[k for k in active if t-self.last[k]>=5.-1e-9]
        for k in emitted:
            self.last[k]=t
        return emitted


def run():
    src=f.ROOT/'events.json'
    write_json(ROOT/'plan.json',dict(source=sha256(src),script=sha256(__file__),
               primary=MODES[0],duration=1.2,posthoc=True,delay=.2))
    rows=f.d.read(src)
    records=[]
    diagnose=[]
    for r in rows:
        c=f.d.read(f.ROOT/f"fold{r['fold']}.json")['head']
        seq=Order(c['field_level'])
        fusion=f.Fusion(c)
        events={m:[] for m in MODES+f.MODES}
        coverage=[]
        for obs in r['signals']:
            t,seg,m,a,g=obs
            for method in seq.step(*obs)+fusion.step(*obs):
                events[method].append(t)
            if r['contact'] and m is not None and 1.2<=r['contact']-t<=3.2:
                coverage.append((m>c['field_level'],a>.5 and g>0,
                    a>.5 and g>0 and f.joint_score(m,a,c)>c['instant']))
        if any(events[k]!=r[k] for k in f.MODES):
            raise ValueError('Causal replay mismatch')
        if r['contact']:
            diagnose.append(dict(key=r['key'],samples=len(coverage),motion=sum(z[0] for z in coverage),
                appearance=sum(z[1] for z in coverage),coincident=sum(z[0] and z[1] for z in coverage),
                instant=sum(z[2] for z in coverage)))
        records.append(dict(key=r['key'],cohort=r['cohort'],seconds=r['seconds'],contact=r['contact'],**events))
    pos=[r for r in records if r['cohort']=='fight']
    neg=[r for r in records if r['cohort'] in ('main','extra','fresh')]
    assert len(pos)==26 and len(neg)==68 and len({r['key'] for r in records})==116
    table=[]
    for m in MODES:
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        n=sum(len(r[m]) for r in neg)
        table.append(dict(mode=m,hits0=sum(1<=v<=3 for v in leads),
            hits200=sum(1.2<=v<=3.2 for v in leads),premature=sum(v>3.2 for v in leads),
            late=sum(v<1.2 for v in leads),silent=len(pos)-len(leads),alarms=n,
            rate=n*3600/sum(r['seconds'] for r in neg),
            more19=sum(len(r[m]) for r in records if r['cohort']=='actor_only'),
            more3=sum(len(r[m]) for r in records if r['cohort']=='controls80')))
        print(table[-1],[(r['key'],r['contact']-r[m][0]) for r in pos if r[m] and 1.2<=r['contact']-r[m][0]<=3.2])
    write_csv(ROOT/'summary.csv',table)
    write_json(ROOT/'events.json',records)
    write_csv(ROOT/'coverage.csv',diagnose)
    for col in ('samples','motion','appearance','coincident','instant'):
        print(col,sum(v[col] for v in diagnose),sum(v[col]>0 for v in diagnose))


if __name__=='__main__':
    run()
