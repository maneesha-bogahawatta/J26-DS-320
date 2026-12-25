"""Require renewed visual support after an ambiguous multi-person entry."""
from src import overlap_trial as trial, overlap_memory as om, field_fusion as fusion
from src.foundation_io import sha256,write_json,write_csv

read=trial.read
ROOT=trial.ROOT/'crowd'


class Confirm:
    def __init__(self,mode='crowd'):
        if mode not in ('crowd','all','plain'):
            raise ValueError(mode)
        self.mode=mode
        self.last=None
        self.pending=False
        self.alarm=-float('inf')

    def step(self,t,scene,count,smoothed,margin,proposal):
        if self.last is not None and t<=self.last[0]:
            raise ValueError('Clock regression')
        if self.last is None or t-self.last[0]>.6 or scene!=self.last[1]:
            self.pending=False
            self.last=None
        # Entry uses the last two ticks. More than two detections at either
        # tick means the relevant pair is ambiguous.
        ambiguous=count>2 or (self.last is not None and self.last[2]>2)
        confirmed=self.pending and count>0 and smoothed>.5 and margin>0
        self.pending=bool(proposal and (self.mode=='all' or (self.mode=='crowd' and ambiguous)))
        self.last=t,scene,count
        if (confirmed or (proposal and not self.pending)) and t-self.alarm>=5-1e-9:
            self.alarm=t
            return True
        return False


def replay(seq,features,proposals):
    gates={k:Confirm(k) for k in ('crowd','all','plain')}
    events={k:[] for k in gates}
    for (t,scene,b,_),obs in zip(seq,features,strict=True):
        if t!=obs[0]:
            raise ValueError('Mismatched clock')
        for key,gate in gates.items():
            if gate.step(t,scene,len(b),obs[3],obs[4],t in proposals):
                events[key].append(t)
    if events['plain']!=proposals:
        raise ValueError('Proposal drift')
    return events


def main():
    ref=trial.ROOT/'results.json'
    observations=fusion.ROOT/'events.json'
    write_json(ROOT/'plan.json',dict(source=sha256(ref),features=sha256(observations),code=sha256(__file__),
          posthoc=True,primary='crowd',control='all',delay=.2,minimum_appearance=.5,minimum_margin=0.))
    bank={x['key']:x for x in read(observations)}
    records=read(ref)
    extra={r['key'] for r in records if r['cohort']=='extra'}
    results=[]
    for r in records:
        key=r['key']
        seq=[]
        if r['overlap']:
            seq=list(om.em.tr.cached(key,extra))
        features=bank[key]['signals'] if seq else []
        if r['fold']!=bank[key]['fold']:
            raise ValueError('Fold drift')
        events=replay(seq,features,r['overlap'])
        results.append(dict(key=key,contact=r['contact'],seconds=r['seconds'],cohort=r['cohort'],**events))
    pos=[r for r in results if r['cohort']=='fight']
    neg=[r for r in results if r['cohort'] in ('main','extra','fresh')]
    if (len(pos),len(neg),len({r['key'] for r in results}))!=(26,68,113):
        raise ValueError('Roster')
    table=[]
    for name in ('plain','crowd','all'):
        leads=[r['contact']-r[name][0] for r in pos if r[name]]
        false=sum(len(r[name]) for r in neg)
        table.append(dict(method=name,frame=sum(1<=l<=3 for l in leads),
               hits200=sum(1.2<=l<=3.2 for l in leads),early=sum(l>3.2 for l in leads),
               late=sum(l<1.2 for l in leads),silent=len(pos)-len(leads),
               alarms=false,rate=false*3600/sum(r['seconds'] for r in neg),
               robust_0_400=sum(1.4-1e-9<=l<=3 for l in leads)))
    write_json(ROOT/'results.json',results)
    write_csv(ROOT/'summary.csv',table)
    print(table)
    print([(r['key'],r['plain'],r['crowd']) for r in results if r['plain']!=r['crowd']])


if __name__=='__main__':
    main()
