"""Within-camera model diagnosis. Compare observations only to observed history."""
import torch
from torch.nn import functional as F
import numpy as np

from src import local_flow_trial as t, local_flow_audit as a
from src.foundation_io import sha256,write_json,write_csv

OUT=t.flow.OUT/'matched'
MODES=('paired','positive')


def learn(keys,cache,local,constrain):
    # No normal-vs-fight scene contrast. Training observations from the same source
    # form both sides of every contrast. Exclude all detection and availability flags.
    contrasts=[]
    midpoint=[]
    eligible=[]
    for k in keys:
        c,_,_,label=cache[k]
        if label['contact_s'] is None:
            continue
        lead=local[k].new_tensor([label['contact_s']-r['t_s'] for r in c['records']])
        x=local[k][:,1:10]
        visible=local[k][:,0]>0
        event=x[visible & (lead>=1.2) & (lead<=3)]
        reference=x[visible & (lead>3)]
        if not len(event) or not len(reference):
            continue
        contrasts.append((event[:,None]-reference[None]).reshape(-1,9))
        midpoint.append(.5*(event.mean(0)+reference.mean(0)))
        eligible.append(k)
    if len(eligible)<3:
        raise ValueError('Insufficient observed sources')
    d=torch.cat(contrasts)
    w=torch.cat([v.new_full((len(v),),1/(len(v)*len(contrasts))) for v in contrasts])
    scale=(w@d.square()).sqrt().clamp_min(.1)
    x=d/scale
    theta=x.new_zeros(9,requires_grad=True)
    opt=torch.optim.LBFGS([theta],max_iter=80,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad()
        coef=F.softplus(theta) if constrain else theta
        loss=w@F.softplus(-(x@coef))+.1*coef.square().sum()
        loss.backward()
        return loss
    opt.step(objective)
    beta=(F.softplus(theta.detach()) if constrain else theta.detach())/scale
    if not torch.isfinite(beta).all():
        raise ValueError('Nonfinite weights')
    return dict(beta=beta,origin=(torch.stack(midpoint)@beta).median(),train=eligible)


def predict(local,head):
    visible=local[:,0]>0
    score=local[:,1:10]@head['beta']-head['origin']
    return score,visible


def accept(times,proposals,score,visible,hold):
    if hold not in ('abstain','bypass'):
        raise ValueError('Unknown rule')
    result=[]
    for t0 in proposals:
        j=np.searchsorted(times,t0)
        if j>=len(times) or times[j]!=t0:
            raise ValueError('Unsupported clock')
        if (bool(visible[j]) and score[j]>0) or (not bool(visible[j]) and hold=='bypass'):
            result.append(t0)
    return result


def training():
    protocol,_,cache,_,_,local,_=t.prepare(True)
    OUT.mkdir(exist_ok=False,parents=True)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),protocol=protocol,
        primary='paired_abstain',secondary=['paired_bypass','positive_abstain','positive_bypass'],
        same_recording_only=True,exploratory=True))
    for i in range(5):
        keys,_,_=t.base.dt.partitions(protocol['plan'],i)
        for mode in MODES:
            m=learn(keys,cache,local,mode=='positive')
            print(i,mode,len(m['train']),flush=True)
            torch.save(m,OUT/f'{mode}{i}.pt')
    write_json(OUT/'frozen.json',{p.name:sha256(p) for p in OUT.glob('*.pt')})


def run():
    protocol,roster,cache,proxy,visual,local,_=t.prepare(False)
    plan=t.RAW.read(OUT/'plan.json')
    if plan['code']!=sha256(__file__) or protocol!=plan['protocol']:
        raise ValueError('Changed plan')
    more=t.additional(cache,visual,local)
    frozen=t.RAW.read(OUT/'frozen.json')
    prior=t.RAW.read(t.dual.OUT/'results.json')
    by_key={r['source']:r for r in prior['records']['rise']+prior['proxy_rows']['rise']}
    by_key.update({r['source']:dict(warnings=r['rise']) for r in
                   t.RAW.read(t.extra.extra.OUT/'results.json')['records']})
    rows,extra,transfer={},{},{}
    pairs=[]
    for i in range(5):
        fit,dev,test=t.base.dt.partitions(protocol['plan'],i)
        keys=test+(proxy+more if i==0 else [])
        for mode in MODES:
            p=OUT/f'{mode}{i}.pt'
            if sha256(p)!=frozen[p.name]:
                raise ValueError('Changed head')
            head=torch.load(p,weights_only=True,map_location='cpu')
            if set(head['train'])-set(fit) or set(keys)&set(fit+dev):
                raise ValueError('Evaluation overlap')
            for k in keys:
                scores,visible=predict(local[k],head)
                c,_,_,label=cache[k]
                times=np.array([r['t_s'] for r in c['records']])
                if k in test and label['contact_s'] is not None:
                    lead=label['contact_s']-times
                    stats=a.ordering(scores.numpy(),lead,visible.numpy())
                    pairs.append(dict(model=mode,source=k,fold=i,**stats))
                for hold in ('abstain','bypass'):
                    name=mode+'_'+hold
                    alarms=accept(times,by_key[k]['warnings'],scores,visible,hold)
                    row=dict(source=k,start_s=c['start'],end_s=c['end'],warnings=alarms,fold=i,
                             support=int(visible.sum()),total=len(times),**label)
                    group=rows if k in test else transfer if k in proxy else extra
                    group.setdefault(name,[]).append(row)
    stats={k:t.base.dt.audit(rr,protocol['plan'],roster) for k,rr in rows.items()}
    ext_summary={k:t.RAW.summarize(rr) for k,rr in transfer.items()}
    for rr in transfer.values():
        for row in rr:
            row['action_start_proxy_s']=row.pop('contact_s')
    summary={}
    for mode in MODES:
        rr=[r['supported_pairs'] for r in pairs if r['model']==mode and r['supported_pairs'] is not None]
        summary[mode]=dict(n=len(rr),mean=float(np.mean(rr)),median=float(np.median(rr)))
    for k,s in stats.items():
        count=sum(len(r['warnings']) for r in extra[k])
        print(k,s['timely'],s['premature'],s['false_alarms'],count,ext_summary[k]['timely'],ext_summary[k]['false_alarms'])
    print(summary)
    write_csv(OUT/'paired.csv',pairs)
    write_json(OUT/'results.json',dict(records=rows,stats=stats,additional=extra,proxy=transfer,
               ordering=summary,proxy_summary=ext_summary,verified_transfer_contact=None))


if __name__=='__main__':
    torch.set_num_threads(1)
    import sys
    if sys.argv[1:]==['fit']:
        training()
    elif sys.argv[1:]==['evaluate']:
        run()
    else:
        raise ValueError('Specify fit or evaluate')
