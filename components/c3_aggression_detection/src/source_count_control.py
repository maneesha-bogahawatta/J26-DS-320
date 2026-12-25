"""Size-matched post-hoc comparison and one frozen paired replay."""
import numpy as np
from src.clock_sensitivity import raw,rf,torch,aligned,OUT,subset


def compare():
    plan=raw.read(raw.ROOT/'plan.json')
    if raw.sha256(raw.LOCK)!=plan['locked'] or raw.sha256(raw.REFERENCE)!=plan['reference']:
        raise ValueError('Roster changed')
    rows=plan['rows']
    train,dev=[raw.load(rows,role) for role in ('fit','dev')]
    positive=sorted(k for k,v in train[1].items() if v['contact_s'] is not None)
    excluded={k for k in positive if aligned(train[1][k]['contact_s'])}
    if len(positive)!=63 or len(excluded)!=16:
        raise ValueError('Unexpected source counts')
    choice=raw.read(raw.ROOT/'forest/development.json')['choice']
    def refit(drop):
        model=rf.fit(subset(train,set(train[1])-drop))
        scores=rf.predict(model,dev)
        stats,_=raw.evaluate(dev,scores,choice['level'])
        return model,dict(rank=rf.paired_rank(dev,scores)['mean'],hits=stats['timely'],
                          alarms=stats['false_alarms'])
    frozen,actual=refit(excluded)
    prior=raw.read(OUT/'clock_sensitivity.json')['sensitivity']
    if not np.isclose(actual['rank'],prior['overall_rank']['mean']) or actual['hits']!=prior['summary']['timely']:
        raise ValueError('Failed replication')
    rng=np.random.default_rng(20261213)
    controls=[]
    for i in range(39):
        drop=set(rng.choice(positive,len(excluded),replace=False).tolist())
        _,score=refit(drop)
        controls.append(dict(removed=sorted(drop),**score))
        if (i+1)%10==0:
            print(i+1,flush=True)
    report=dict(removed=sorted(excluded),observed=actual,controls=controls,
                at_least_rank=sum(c['rank']>=actual['rank'] for c in controls),
                at_least_hits=sum(c['hits']>=actual['hits'] for c in controls))
    raw.write_json(OUT/'size_controls.json',report)
    print('At least as high',report['at_least_rank'],report['at_least_hits'],flush=True)
    validation=raw.load(rows,'eval')
    summary,outcomes=raw.evaluate(validation,rf.predict(frozen,validation),choice['level'])
    for r in outcomes:
        r['proxy_time_s']=r.pop('contact_s')
    old=raw.read(raw.ROOT/'forest/comparison.json')
    cols=['source','start_s','end_s','proxy_time_s']
    def roster(items):
        return [tuple(item[k] for k in cols) for item in items]
    if roster(outcomes)!=roster(old['records']) or len(outcomes)!=75:
        raise ValueError('Unpaired evaluation')
    raw.write_json(OUT/'comparison.json',dict(summary={**old['summary'],'sensitivity':summary},
        records=outcomes,exploratory=True,verified_contact=False,locked_test_used=False))
    print(summary)


if __name__=='__main__':
    torch.set_num_threads(2)
    compare()
