"""Post-hoc counterfactual veto. Perturb past evidence only."""
import torch
from src import motion_tiles as m
from src.transition_agreement import merge
from src.foundation_io import write_csv,write_json,sha256


def reverse(x):
    # Reverse the order of measured flow maps, not the vector directions.
    return x.reshape(-1,3,3,12,12).flip(1).reshape_as(x)


def repeat(x):
    return x[:,-3:].repeat(1,3,1,1)


def run():
    torch.set_num_threads(1)
    rows=m.read(m.OUT/'events.json')
    data=m.load()
    hours=sum(r['seconds'] for r in m.read(m.prior.pc.OUT/'plan.json')['rows'])/3600
    write_json(m.OUT/'order_plan.json',dict(script=sha256(__file__),source=sha256(m.OUT/'events.json'),
               exploratory=True,gate='score above cutoff and both counterfactuals below',
               strict='both counterfactuals below zero'))
    details=[]
    for i in range(5):
        s=torch.load(m.OUT/f'fold{i}.pt',weights_only=True,map_location='cpu')
        nets=[]
        for state in s['models']:
            net=m.network()
            net.load_state_dict(state)
            nets.append(net.eval())
        for r in rows:
            if r['fold']!=i:
                continue
            x,t,_,_=data[r['key']]
            if r['key'] in s['train']+s['dev'] or t.tolist()!=r['times'] or r['level']!=s['level']:
                raise ValueError('Source or clock')
            level=s['level']
            idx=[j for j,v in enumerate(r['values']) if v>level]
            samples=x[idx]
            orig=m.predict(nets,samples)
            if not torch.allclose(orig,torch.tensor(r['values'])[idx],atol=1e-5):
                raise ValueError('Score drift')
            rev=m.predict(nets,reverse(samples))
            static=m.predict(nets,repeat(samples))
            for j,v,a,b in zip(idx,orig.tolist(),rev.tolist(),static.tolist()):
                details.append(dict(key=r['key'],fold=i,t=r['times'][j],score=v,cutoff=level,
                                    reverse=a,repeat=b))
            for mode,bound in [('order',level),('strict',0.)]:
                keep=[max(a,b)<=bound for a,b in zip(rev.tolist(),static.tolist())]
                fired=m.prior.alarms(keep,t[idx].tolist(),.5)
                r[mode]=fired
                r[mode+'_combined']=merge(r['contrast'],fired)
    results=[]
    for name in ('order','strict','order_combined','strict_combined'):
        pos=[r for r in rows if r['contact'] is not None]
        neg=[r for r in rows if r['contact'] is None]
        def status(r):
            return m.prior.cohort.classify(r['contact'],next(iter(r[name]),None))
        counts=[sum(len(r[name]) for r in neg if r['fold']==i) for i in range(5)]
        results.append(dict(model=name,**{s:sum(status(r)==s for r in pos) for s in ('timely','premature','late','no_precontact')},
          rescued=sum(r['silent'] and status(r)=='timely' for r in pos),counts=counts,
          assigned=sum(len(r[name]) for r in neg if r['assigned'])/hours,
          mean=sum(counts)/(5*hours),worst=max(counts)/hours))
    write_csv(m.OUT/'counterfactuals.csv',details)
    write_csv(m.OUT/'order.csv',results)
    print(results)


if __name__=='__main__':
    run()
