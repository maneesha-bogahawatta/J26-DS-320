"""Secondary hypothesis. Confirm original alarms with changes in visible people or pair evidence."""
from collections import deque
import numpy as np
from src import dyad_replay as dr, approach_support as support
from src.foundation_io import sha256,read_csv,write_csv,write_json

OUT=dr.ROOT/'confirm'
VARIANTS=('entry','pair','either','v1_either','actor_either','persistent')


class Confirmation:
    """Buffered causal evidence. Only learned model proposals can create an alarm."""
    def __init__(self):
        self.history=deque()
        self.last=dict.fromkeys(VARIANTS,-np.inf)

    def step(self,t,segment,visible,dyad,v1,actor):
        if self.history:
            lag=t-self.history[-1][0]
            if lag<=0:
                raise ValueError('Bad clock')
            if lag>.65 or segment!=self.history[-1][1]:
                self.history.clear()
        self.history.append((t,segment,visible,dyad))
        while t-self.history[0][0]>5.:
            self.history.popleft()
        if len(self.history)<4 or not (v1 or actor):
            return [],None
        rows=list(self.history)
        old,latest=rows[:-2],rows[-2:]
        # Count an emergence after a majority of recent observations with no visible person.
        # A camera cut cannot provide the missing baseline.
        entry=max(v[2] for v in latest)>0 and np.median([v[2] for v in old])==0.
        peak=max(v[3] for v in latest)
        # Above the product of both neutral classifier outputs, and unusual for the last 5 s.
        pair=peak>max(.25,np.quantile([v[3] for v in old],.90,method='higher'))
        either=entry or pair
        flags=dict(entry=entry,pair=pair,either=either,v1_either=either and v1,actor_either=either and actor,
                   persistent=pair or (entry and min(v[2] for v in latest)>0))
        output=[]
        for name,flag in flags.items():
            if flag and t-self.last[name]>=5.-1e-9:
                self.last[name]=t
                output.append(name)
        return output,dict(entry=bool(entry),pair=bool(pair),v1=v1,actor=actor)


def run():
    write_json(OUT/'proposal.json',dict(primary='either',variants=VARIANTS,script=sha256(__file__),
              clocks=sha256(dr.ROOT/'clocks.csv'),method='exploratory',manual=False))
    older=dr.OLD
    data,extra=dr.rp.streams()
    plan,rows,more=dr.plan_sources()
    roster,_=older.base.dt.b.split_plan()
    scores={}
    for r in read_csv(dr.ROOT/'clocks.csv'):
        scores.setdefault(r['source'],{})[float(r['t'])]=float(r['two_stage'])
    modes={m:[] for m in VARIANTS}
    checks=[]
    for k,obj in data.items():
        folder=older.extra.ROOT if k in more else dr.inp.det.OUT
        times={m:[] for m in VARIANTS}
        monitor=Confirmation()
        with np.load(folder/(k+'.npz'),allow_pickle=False) as z:
            offsets,boxes=z['offsets'],z['observed']
            if not np.array_equal(z['times'],list(scores[k])) or not set(obj['raw']).issubset(scores[k]):
                raise ValueError('Unpaired clocks')
            for t,c,lo,hi in zip(z['times'],z['segment'],offsets[:-1],offsets[1:],strict=True):
                visible=support.salience(boxes[lo:hi],z['wh'][1])
                out,flags=monitor.step(float(t),int(c),visible,scores[k][t],t in obj['V1'],t in obj['actor'])
                for name in out:
                    times[name].append(float(t))
                if flags:
                    checks.append(dict(source=k,t=t,**flags))
        for name in modes:
            modes[name].append(older.teacher_replay.replay_row(obj['row'],[times[name]],lambda t:True))
    table=[]
    ref={k for k,v in data.items() if older.audit.outcome(v['row'])=='timely'}
    for name,rr in modes.items():
        main=[r for r in rr if r['source'] not in extra]
        ext=[r for r in rr if r['source'] in extra]
        s=older.audit.first_stats(main,ref)
        check=older.base.dt.audit(main,plan,roster)
        n=sum(len(r['warnings']) for r in ext)
        if check['timely']!=s['timely'] or abs(sum(r['end_s']-r['start_s'] for r in ext)-1064)>1e-6:
            raise ValueError('Exposure or recount')
        table.append(dict(method=name,timely=s['timely'],recall=s['recall'],premature=s['premature'],
               late=s['late'],silent=s['silent'],early_total=s['pre_window_alarms'],main=s['false_alarms'],
               per_hour=s['per_hour'],extra=n,extra_per_hour=n*3600/1064,delay_200ms=s['delay_hits']['200']))
        print(name,s['timely'],s['premature'],s['pre_window_alarms'],s['false_alarms'],n,s['delay_hits']['200'])
    write_csv(OUT/'checks.csv',checks)
    write_csv(OUT/'comparison.csv',table)
    write_json(OUT/'results.json',dict(records=modes,summary=table))


if __name__=='__main__':
    run()
