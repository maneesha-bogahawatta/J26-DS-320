"""Fit cross-scene activity evidence to the timing task using within-recording contrasts."""
import argparse
import json
import numpy as np
import torch
from src import interaction_examples as ex, interaction_rank as rank
from src.foundation_io import sha256,write_json,write_csv

rp=ex.rp
ROOT=ex.ROOT/'study'
MODES=('detail','actions','combined')
read=ex.read


def blocks(x,heads):
    d=rank.representation(x,'detail')
    a=np.stack([rank.representation(x,n.split('_')[1])@h['beta']-h['level']
                for n,h in sorted(heads.items()) if not n.endswith('_blur')],axis=1)
    return d,a


def transform(x,heads,model):
    d,a=blocks(x,heads)
    a=(a-np.array(model['mean']))/np.array(model['scale'])
    a=np.clip(a,-3.,3.)/2
    d=d/model['rms']
    return {'detail':d,'actions':a,'combined':np.column_stack((d,a))}[model['mode']]


def learn(x,y,ids,heads,mode):
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid data')
    d,a=blocks(x,heads)
    model=dict(mode=mode,mean=a.mean(0).tolist(),scale=a.std(0).clip(.05).tolist(),
               rms=float(np.sqrt(np.mean(np.sum(d*d,axis=1)))))
    if model['rms']<=1e-9:
        raise ValueError('No detail')
    bank=transform(x,heads,model)
    # Within-source contrasts alone determine the direction.
    # Between-source data are used only for normalization and the separate control guard.
    head=rank.fit(bank,y,ids)
    normal=[k for k in sorted(set(ids)) if not np.any(y[ids==k])]
    if not normal:
        raise ValueError('No control observations')
    z=bank@head['beta']
    peaks=[float(np.max(z[ids==k])) for k in normal]
    return dict(model,**head,guard=max(head['level'],float(np.median(peaks))),
                normal=normal,examples=len(ids))


def load_fit(keys,hashes):
    x,y,ids=[],[],[]
    for k in keys:
        p=ex.ROOT/(k+'.npz')
        if sha256(p)!=hashes[k]:
            raise ValueError('Changed input')
        with np.load(p,allow_pickle=False) as z:
            for r,pair in zip(json.loads(str(z['meta'])),z['x'],strict=True):
                x.append(pair)
                ids.append(k)
                y.append(r['label'])
    return np.array(x,float),np.array(y),np.array(ids)


def fit():
    torch.set_num_threads(1)
    heads=rp.frozen()
    inp=read(ex.ROOT/'inputs.json')
    if inp['code']!=sha256(ex.__file__) or inp['selector']!=sha256(rp.__file__) or inp['crop']!=sha256(rp.view.__file__):
        raise ValueError('Inputs changed')
    hashes=read(ex.ROOT/'hashes.json')
    write_json(ROOT/'plan.json',dict(script=sha256(__file__),inputs=sha256(ex.ROOT/'inputs.json'),
         data=sha256(ex.ROOT/'hashes.json'),weights=sha256(rank.ROOT/'weights.json'),
         primary='combined_guard',secondary='unadjusted midpoint and individual feature groups',
         base='rise',modes=MODES,development_used=False,exploratory=True))
    receipt={}
    for i in range(5):
        keys,dev,test=rp.trial.base.dt.partitions(inp['plan'],i)
        if set(keys)&set(dev+test):
            raise ValueError('Overlapping sources')
        x,y,ids=load_fit(keys,hashes)
        models={n:learn(x,y,ids,heads,n) for n in MODES}
        p=ROOT/f'fold{i}.json'
        write_json(p,dict(fit=keys,models=models))
        receipt[p.name]=sha256(p)
        print(i,len(y),int(y.sum()),len(models['combined']['sources']))
    write_json(ROOT/'frozen.json',receipt)


def evaluate():
    heads=rp.frozen()
    receipt=read(ROOT/'frozen.json')
    protocol=read(ROOT/'plan.json')
    if protocol['script']!=sha256(__file__) or protocol['weights']!=sha256(rank.ROOT/'weights.json'):
        raise ValueError('Drift')
    data,extra=rp.streams()
    plan=read(ex.ROOT/'inputs.json')['plan']
    hashes=read(rp.ROOT/'hashes.json')
    rows={}
    margins=[]
    for i in range(5):
        path=ROOT/f'fold{i}.json'
        if sha256(path)!=receipt[path.name]:
            raise ValueError('Weight drift')
        fold=read(path)
        train,dev,test=rp.trial.base.dt.partitions(plan,i)
        targets=test+(sorted(extra) if i==0 else [])
        if train!=fold['fit'] or set(targets)&set(train+dev):
            raise ValueError('Split drift')
        for k in targets:
            item=data[k]
            if item['row']['fold']!=i:
                raise ValueError('Unpaired model')
            x=np.empty((0,2,512))
            meta=[]
            if item['rise']:
                p=rp.ROOT/(k+'.npz')
                if sha256(p)!=hashes[k]:
                    raise ValueError('Proposal changed')
                with np.load(p,allow_pickle=False) as z:
                    meta=json.loads(str(z['meta']))
                    x=z['x'].astype(float)
            for name,m in fold['models'].items():
                raw=transform(x,heads,m)@m['beta']
                scores={r['t']:float(s) for r,s in zip(meta,raw,strict=True)}
                for t in item['rise']:
                    margins.append(dict(key=k,fold=i,time=t,head=name,value=scores.get(t),level=m['level'],guard=m['guard']))
                for level in ('level','guard'):
                    accepted=rp.trial.teacher_replay.replay_row(item['row'],[item['rise']],
                                  lambda t:scores.get(t,-np.inf)>m[level])
                    rows.setdefault(name+'_'+level,[]).append(accepted)
    roster,_=rp.trial.base.dt.b.split_plan()
    ref={k for k,r in data.items() if rp.trial.audit.outcome(r['row'])=='timely'}
    table=[]
    for name,rr in rows.items():
        main=[r for r in rr if r['source'] not in extra]
        ext=[r for r in rr if r['source'] in extra]
        s=rp.trial.audit.first_stats(main,ref)
        check=rp.trial.base.dt.audit(main,plan,roster)
        if check['timely']!=s['timely'] or abs(sum(r['end_s']-r['start_s'] for r in ext)-1064)>1e-6:
            raise ValueError('Exposure or recount')
        n=sum(len(r['warnings']) for r in ext)
        table.append(dict(method=name,timely=s['timely'],recall=s['recall'],premature=s['premature'],
               late=s['late'],silent=s['silent'],early_total=s['pre_window_alarms'],main=s['false_alarms'],
               per_hour=s['per_hour'],extra=n,extra_per_hour=n*3600/1064,delay_200ms=s['delay_hits']['200']))
        print(name,s['timely'],s['premature'],s['pre_window_alarms'],s['false_alarms'],n,s['delay_hits']['200'])
    write_json(ROOT/'results.json',dict(records=rows,summary=table))
    write_csv(ROOT/'comparison.csv',table)
    write_csv(ROOT/'margins.csv',margins)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['fit','evaluate'])
    fit() if p.parse_args().step=='fit' else evaluate()
