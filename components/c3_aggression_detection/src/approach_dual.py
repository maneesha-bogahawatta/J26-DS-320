"""Exploratory late fusion of two original alarm streams with dynamic-only vetoes."""
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np

from src import approach_forecast as af, approach_support as support, teacher_replay as rep
from src import approach_audit as check
from src.foundation_io import write_json,sha256

OUT = af.inputs.OUT/'dual'
MODES = ('rise','unusual','language','both')


class Evidence:
    """Score a proposed alarm relative to its own camera's recent past."""
    def __init__(self,axes):
        self.axes = axes
        self.records = []
        self.last = None
        self.segment = None
        self.emitted = {mode:-np.inf for mode in MODES}

    def step(self,t,segment,height,code,proposal):
        if self.last is not None and t<=self.last:
            raise ValueError('Repeated timestamp')
        if self.last is not None and (t-self.last>.65 or segment!=self.segment):
            self.records.clear()
        self.segment,self.last = segment,t
        text = float(F.normalize(code,dim=0)@self.axes.mean(0))
        self.records = [r for r in self.records if t-r[0]<=30.]
        self.records.append((t,height,text))
        if not proposal:
            return []
        recent = [r for r in self.records if t-r[0]<=5.]
        if len(recent)<4:
            return []
        peak = max(r[1] for r in recent[-2:])
        previous = [r[1] for r in recent[:-2]]
        if peak<=np.median(previous):
            return []
        background = [r[1] for r in self.records[:-2]]
        rare = peak>np.quantile(background,.95,method='higher')
        verbal = np.mean([r[2] for r in recent[-2:]])>np.mean([r[2] for r in recent[:-2]])
        flags = dict(rise=True,unusual=rare,language=verbal,both=rare and verbal)
        accepted=[]
        for name in MODES:
            if flags[name] and t-self.emitted[name]>=5.-1e-9:
                self.emitted[name]=t
                accepted.append(name)
        return accepted


def play(k,v1,actor,axes,cache):
    for f in ('source','start_s','end_s','contact_s','fold'):
        if v1[f]!=actor[f]:
            raise ValueError('Pair mismatch')
    all_times = set(v1['warnings']+actor['warnings'])
    outcomes = {name:[] for name in MODES}
    gate = Evidence(axes)
    with np.load(af.inputs.OUT/(k+'.npz'),allow_pickle=False) as z:
        if not all_times.issubset(set(z['times'])):
            raise ValueError('Clock mismatch')
        data,offsets = z['observed'],z['offsets']
        for t,segment,lo,hi,code in zip(z['times'],z['segment'],offsets,offsets[1:],cache[k][2]):
            height = support.salience(data[lo:hi],z['wh'][1])
            for name in gate.step(float(t),segment,height,code,t in all_times):
                outcomes[name].append(float(t))
    return {name:rep.replay_row(actor,[times],lambda t:True) for name,times in outcomes.items()}


def run():
    torch.set_num_threads(1)
    plan,roster,cache,proxy,_,_,axes = af.load_data()
    data = af.raw.read(af.sp.ROOT/'checks/results.json')['records']
    external = af.raw.read(af.sp.ROOT/'transfer/results.json')['records']
    results,extras = {},{}
    for is_proxy in [False,True]:
        first,second = (external['V1_0'], external['actor_0']) if is_proxy else (data['V1_all'],data['change_motion'])
        models = [{r['source']:r for r in items} for items in (first,second)]
        if set(models[0])!=set(models[1]):
            raise ValueError('Unpaired')
        for k in models[0]:
            a,b=[dict(x[k]) for x in models]
            if is_proxy:
                for r in (a,b):
                    r.update(fold=0,contact_s=r.pop('action_start_proxy_s'),frame_interval_s=cache[k][3]['frame_interval_s'])
            rr=play(k,a,b,axes,cache)
            for mode,row in rr.items():
                (extras if is_proxy else results).setdefault(mode,[]).append(row)
    proxy_stats={mode:af.raw.summarize(rows) for mode,rows in extras.items()}
    for rows in extras.values():
        if set(r['source'] for r in rows)!=set(proxy):
            raise ValueError('Missing transfer coverage')
        for row in rows:
            row['action_start_proxy_s']=row.pop('contact_s')
    summary={mode:af.dt.audit(rows,plan,roster) for mode,rows in results.items()}
    ref={r['source'] for r in data['V1_all'] if check.outcome(r)=='timely'}
    audits={mode:check.first_stats(rows,ref) for mode,rows in results.items()}
    for mode,s in summary.items():
        p=proxy_stats[mode]
        print(mode,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],s['pre_window_alarms'],
              'proxy',p['timely'],p['premature'],p['false_alarms'])
    write_json(OUT/'results.json',dict(script=sha256(Path(__file__)),post_hoc=True,summary=summary,
               paired=audits,records=results,proxy_stats=proxy_stats,proxy_rows=extras))


if __name__=='__main__':
    run()
