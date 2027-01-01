"""Scene-relative CLIP evidence with a normal-calibrated two-observation trigger."""
import math
import numpy as np
from src import rgb_phase_reference as ref,half_tick_audit as audit
from src.foundation_io import sha256,write_json,write_csv

h,read=ref.h,ref.read
OUT=ref.tail.OUT/'trial'
CLOCKS=('original','shifted')
POLICIES=('previous','instant','persistent','combined')


class Trigger:
    def __init__(self,scales):
        self.scales=scales
        self.last=None

    def step(self,t,appearance,margin):
        if not all(map(math.isfinite,[t,appearance,margin])) or self.last and t<=self.last[0]:
            raise ValueError('Invalid time or score')
        # The underlying monitor returns .5 appearance and zero margin on reset.
        strength=min(max(0.,appearance-.5)/self.scales[0],max(0.,margin)/self.scales[1])
        sustained=min(strength,self.last[1]) if self.last and t-self.last[0]<=.6 else 0.
        self.last=t,strength
        return dict(instant=strength,persistent=sustained)


def score(rows,scales):
    monitor=Trigger(scales)
    return [(v['t'],monitor.step(v['t'],v['appearance'],v['margin'])) for v in rows]


def fit(dev):
    # Equal weight per recording. No shifted or held streams for calibration.
    scales=np.sqrt(np.mean([np.mean([[(v['appearance']-.5)**2,v['margin']**2] for v in seq],0)
                             for seq in dev.values()],0)).clip(1e-6).tolist()
    trace=[q for seq in dev.values() for _,q in score(seq,scales)]
    return dict(scales=scales,levels={k:max(q[k] for q in trace) for k in ('instant','persistent')},
                normal=sorted(dev))


def issue(rows,state):
    tr=score(rows,state['scales'])
    return {k:h.s.rec.merge([t for t,q in tr if q[k]>level]) for k,level in state['levels'].items()}


def table(rows):
    out=[]
    for mode in POLICIES:
        for delay in (0.,.2):
            hits=[]
            for clock in CLOCKS:
                rr=[dict(r,times=r[clock][mode]) for r in rows]
                s=audit.summarize(rr,'times',delay)
                s.update(policy=mode,clock=clock)
                out.append(s)
                hits.append({r['key'] for r in rr if r['contact'] is not None and r['times']
                    and h.cohort.classify(r['contact'],r['times'][0]+delay)=='timely'})
            for r in out[-2:]:
                r['stable']=len(hits[0]&hits[1])
    return out


def run():
    native=read(ref.OUT/'hashes.json')
    shifted=read(ref.tail.OUT/'hashes.json')
    plans=[read(x/'plan.json') for x in (ref.OUT,ref.tail.OUT,h.pc.OUT)]
    if (plans[0]['models']!=plans[1]['models'] or plans[1]['models']!=plans[2]['models']
        or plans[0]['base']!=plans[1]['base'] or plans[0]['base']!=sha256(h.OUT/'plan.json')):
        raise ValueError('Clock models')
    def orig(k):
        p=ref.OUT/(k+'.json')
        if sha256(p)!=native[p.name]:
            raise ValueError('Native scores changed')
        return read(p)
    models=[fit(orig('dev'+str(i))) for i in range(5)]
    write_json(OUT/'plan.json',dict(code=sha256(__file__),models=models,primary='combined',
               controlled='instant vs persistent',novelty='no upstream proposals',reference=sha256(h.OUT/'results.json'),
               native=sha256(ref.OUT/'hashes.json'),shifted=sha256(ref.tail.OUT/'hashes.json')))
    rows=[]
    control={r['key']:r for r in plans[2]['rows']}
    for r in read(h.OUT/'results.json'):
        k=r['key']
        state=models[r['fold']]
        if k in state['normal']:
            raise ValueError('Threshold overlap')
        if r['contact'] is not None:
            p=ref.tail.OUT/(k+'.json')
            if sha256(p)!=shifted[k]:
                raise ValueError('Changed score')
        else:
            p=h.pc.OUT/(k+'.json')
            if control[k]['fold']!=r['fold'] or control[k]['seconds']!=r['seconds']:
                raise ValueError('Control mismatch')
            if read(h.pc.OUT/'alarms'/p.name)['sha']!=sha256(p):
                raise ValueError('Control drift')
        row={j:r[j] for j in ('key','contact','fold','seconds')}
        for clock,seq in zip(CLOCKS,(orig(k),read(p))):
            if r['contact'] is not None and max(v['t'] for v in seq)>=r['contact']:
                raise ValueError('Post-boundary')
            alerts=issue(seq,state)
            row[clock]=dict(**alerts,previous=r[clock],combined=h.s.rec.merge(r[clock],alerts['persistent']))
        rows.append(row)
    if len({r['key'] for r in rows})!=94 or sum(r['contact'] is not None for r in rows)!=26:
        raise ValueError('Roster')
    summary=table(rows)
    write_csv(OUT/'summary.csv',summary)
    write_json(OUT/'events.json',rows)
    for r in summary:
        if r['delay']==0:
            print(r['clock'],r['policy'],r['timely'],r['stable'],r['premature'],r['alarms'])


if __name__=='__main__':
    run()
