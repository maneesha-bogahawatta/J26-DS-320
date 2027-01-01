"""Only veto existing alarms. Omission votes use the prefix through the proposal."""
import torch
import numpy as np
from src import omission_fit as fit
from src.foundation_io import write_json,write_csv,sha256

c=fit.common
read=c.read
OUT=fit.OUT


def accept(votes):
    if not votes:
        raise ValueError('Empty vote')
    return 3*sum(votes)>=2*len(votes)


def variants(i):
    a,f,_=c.pc.states(i)
    learned=read(OUT/f'fold{i}.json')
    positive=learned['rows'][0]['forecast_sources']
    # Tensor order follows train, not sorted source IDs.
    ids=[k for k in f['train'] if k in positive]
    if ids!=[r['drop'] for r in learned['rows'][1:]]:
        raise ValueError('Positive order')
    for r in learned['rows']:
        omit=r['drop']
        actor=dict(axis=torch.tensor(r['actor'],dtype=torch.double),level=r['threshold'])
        refs=dict(positive=a['refs']['positive'][[k!=omit for k in ids]],negative=a['refs']['negative'])
        model=dict(axes=torch.tensor(r['forecast'],dtype=torch.double)[:,None],level=torch.tensor([r['level']],dtype=torch.double))
        state=dict(vision=a['vision'],heads=dict(contrast=actor),refs=refs)
        yield model,state


def votes(x,times,scenes,heads,events):
    lookup={times.index(t):t for t in events}
    results={t:[] for t in events}
    end=max(lookup)+1
    for model,state in heads:
        monitor=c.cp.bm.Monitor(model,state)
        previous=False
        for j in range(end):
            v=monitor.step(times[j],x[j],int(scenes[j]))
            active=v['actor_warning'] or v['alarm']
            if j in lookup:
                prior=previous and scenes[j]==scenes[j-1] and times[j]-times[j-1]<=.6
                results[times[j]].append(bool(active or prior))
            previous=active
    return results


def run():
    torch.set_num_threads(1)
    plan=read(c.pc.OUT/'plan.json')
    roster=read(c.pc.pp.pc.OUT/'recount.json')['rows']
    _,_,bank,_=fit.prepare()
    bank.update(fit.d.backgrounds())
    heads=[list(variants(i)) for i in range(5)]
    details=[]
    def gate(k,i,events,alarms,kind):
        if len(events)!=len(alarms) or any(not 0<=u-t<=5 for t,u in zip(events,alarms)):
            raise ValueError('Unpaired event')
        if not events:
            return []
        x,times=bank[k]
        with np.load(c.pc.fc.ROOT/(k+'.npz')) as z:
            scenes=z['segment']
        result=votes(x,times,scenes,heads[i],events)
        kept=[]
        for t,u in zip(events,alarms):
            full,*support=result[t]
            if not full:
                raise ValueError('Full model mismatch '+k)
            passed=accept(support)
            details.append(dict(key=k,fold=i,kind=kind,proposal=t,warning=u,
                                votes=sum(support),total=len(support),passed=passed))
            if passed:
                kept.append(u)
        return kept
    controls=[]
    for r in plan['rows']:
        k=r['key']
        q=read(c.OUT/(k+'.json'))
        kept=[gate(k,i,q['base'][i],q['alerts'][i],'control') for i in range(5)]
        controls.append(dict(key=k,seconds=r['seconds'],assigned=r['fold'],kept=kept))
    fights=[]
    for r in roster:
        if r['contact'] is None:
            continue
        k,i=r['key'],r['fold']
        if k not in read(OUT/f'fold{i}.json')['held']:
            raise ValueError('Not held out')
        kept=gate(k,i,r['base'],r['delayed'],'fight')
        fights.append(dict(key=k,fold=i,lead=None if not kept else r['contact']-kept[0]))
    if len(fights)!=26 or len(controls)!=68:
        raise ValueError('Cohort drift')
    lead=[r['lead'] for r in fights if r['lead'] is not None]
    hours=sum(r['seconds'] for r in controls)/3600
    counts=[sum(len(r['kept'][i]) for r in controls) for i in range(5)]
    assigned=sum(len(r['kept'][r['assigned']]) for r in controls)
    stats=dict(hits=sum(1<=t<=3 for t in lead),early=sum(t>3 for t in lead),late=sum(t<1 for t in lead),
               silent=26-len(lead),assigned=assigned,assigned_rate=assigned/hours,counts=counts,
               per_hour=[n/hours for n in counts],mean=sum(counts)/5/hours)
    write_json(OUT/'result.json',dict(code=sha256(__file__),stats=stats,controls=controls,fights=fights))
    write_csv(OUT/'votes.csv',details)
    print(stats)


if __name__=='__main__':
    run()
