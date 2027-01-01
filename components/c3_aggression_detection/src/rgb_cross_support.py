"""Causal arbitration over two staggered models. An RGB score cannot issue a warning alone."""
from src import rgb_phase_trial as trial
from src.foundation_io import write_csv,write_json,sha256

h,read=trial.h,trial.read
OUT=trial.OUT/'support'


class Arbiter:
    def __init__(self):
        self.last=-1.
        self.evidence={}
        self.pending={}
        self.fire=-float('inf')

    def step(self,t,side,proposal,support):
        if t<=self.last or side not in (0,1):
            raise ValueError('Non-monotone or invalid input')
        self.last=t
        other=1-side
        if proposal:
            self.pending[side]=t
        if support:
            self.evidence[side]=t
        recent=lambda bank,k: t-bank.get(k,-float('inf'))<=.25+1e-8
        accept=(proposal and recent(self.evidence,other)) or (support and recent(self.pending,other))
        if accept:
            self.pending.clear()
        if accept and t-self.fire>=5-1e-9:
            self.fire=t
            return True
        return False


def combine(streams,proposals,state):
    bank=[]
    for side,seq in enumerate(streams):
        trigger=trial.Trigger(state['scales'])
        alarms=set(proposals[side])
        if not alarms.issubset({row['t'] for row in seq}):
            raise ValueError('Unmatched proposal')
        for row in seq:
            t=row['t']
            evidence=trigger.step(t,row['appearance'],row['margin'])
            bank.append((t,side,t in alarms,h.pc.pp.pc.support(row),
                         evidence['instant']>state['levels']['instant']))
    result={}
    for j,key in enumerate(('positive','high')):
        arbiter=Arbiter()
        result[key]=[r[0] for r in sorted(bank) if arbiter.step(*r[:3],r[3+j])]
    return result


def run():
    plan=read(trial.OUT/'plan.json')
    if plan['code']!=sha256(trial.__file__) or plan['reference']!=sha256(h.OUT/'results.json'):
        raise ValueError('Changed reference')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),base=sha256(trial.OUT/'plan.json'),
               primary='positive',ablation='high',tolerance=.25,cooldown=5))
    rows=[]
    for row in read(h.OUT/'results.json'):
        k=row['key']
        path=(trial.ref.tail.OUT if row['contact'] is not None else h.pc.OUT)/(k+'.json')
        native=read(trial.ref.OUT/path.name)
        shifted=read(path)
        row.update(combine([native,shifted],[row['original'],row['shifted']],plan['models'][row['fold']]))
        rows.append(row)
    table=[trial.audit.summarize(rows,name,delay) for name in ('earliest','positive','high') for delay in (0.,.2,.4)]
    write_json(OUT/'events.json',rows)
    write_csv(OUT/'summary.csv',table)
    print(table[::3])


if __name__=='__main__':
    run()
