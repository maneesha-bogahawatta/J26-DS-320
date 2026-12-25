"""Paired offline CPU study with source-separated contact labels."""
import argparse
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from src.redid26_v1_compare import assign,aggregate,validate,split_plan,DEFAULT,WORK,P,study,raw
from src.redid26_v1_report import recount
from src.redid26_inputs import ROOT


def inputs(roster):
    cache={}
    batches=[study.bundle(study.OUT/name) for name in
             ('whole_recording_pilot_v1','whole_recording_expanded_v1','redid_dancing_screen_v1','avenue_controls_20261216')]
    batches.append(study.bundle(WORK))
    for contexts,d,e in batches:
        for c in contexts:
            k=c['video_id']
            if k not in roster:
                continue
            r=roster[k]
            if k in cache or c['start']!=0 or c['end']<r['end']-1e-6 or c.get('source_sha256',r['digest'])!=r['digest']:
                raise ValueError('Source mismatch '+k)
            indices,x=P.features_for(c,d,e,pose=False)
            records=[row for row in c['records'] if row['t_s']<r['end']]
            keep=indices<len(records)
            if not keep.any() or len(set(indices.tolist()))!=len(indices):
                raise ValueError(k)
            cache[k]=(dict(c,records=records,end=r['end']),indices[keep],torch.from_numpy(x[keep]).double(),
                      dict(contact_s=r['onset'],frame_interval_s=1/r['fps'],kind=r['group']))
    if set(cache)!=set(roster):
        raise ValueError('Incomplete cache')
    return cache


def features(x):
    x=x[:,:-1]
    a,b=x.chunk(2,dim=1)
    return torch.cat([F.normalize(a),F.normalize(b)],1)


def kernel(x,y):
    return torch.exp(-torch.cdist(x,y).square()/2.)


def fit(cache,keys):
    chunks=[]
    for k in keys:
        context,indices,x,label=cache[k]
        t=label['contact_s']
        y=[P.target(t-context['records'][i]['t_s']) if t is not None else 0 for i in indices]
        for cls in (0,1):
            part=x[[j for j,v in enumerate(y) if v==cls]]
            if len(part):
                chunks.append((cls,part))
    return fit_chunks(chunks,keys)


def fit_chunks(chunks,keys):
    counts=[sum(c==i for c,_ in chunks) for i in (0,1)]
    if not all(counts):
        raise ValueError('Missing training class')
    x=features(torch.cat([z for _,z in chunks]))
    y=torch.cat([x.new_full((len(z),),float(c)) for c,z in chunks])
    w=torch.cat([x.new_full((len(z),),.5/(len(z)*counts[c])) for c,z in chunks])
    gram=kernel(x,x)
    a=torch.zeros_like(y,requires_grad=True)
    bias=x.new_zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([a,bias],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        pred=gram@a
        loss=F.binary_cross_entropy_with_logits(pred+bias,y,weight=w,reduction='sum')+.001*a.dot(pred)
        loss.backward()
        return loss
    opt.step(closure)
    if not torch.isfinite(a).all() or not torch.isfinite(bias):
        raise ValueError('Nonfinite fit')
    return dict(x=x,a=a.detach(),bias=bias.detach(),keys=keys)


def predict(cache,keys,model):
    if set(keys)&set(model['keys']):
        raise ValueError('Training overlap')
    contexts,labels,scores=[],{},[]
    for k in keys:
        c,indices,x,label=cache[k]
        contexts.append(c)
        labels[k]=label
        values=(kernel(features(x),model['x'])@model['a']+model['bias']).sigmoid()
        s=[None]*len(c['records'])
        for i,v in zip(indices,values.tolist(),strict=True):
            s[i]=v
        scores.append(s)
    return (contexts,labels),scores


def diagnosis(records):
    pos=[r for r in records if r['contact_s'] is not None]
    any_hit=sum(any(1<=r['contact_s']-t<=3 for t in r['warnings']) for r in pos)
    first=sum(bool(r['warnings']) and 1<=r['contact_s']-r['warnings'][0]<=3 for r in pos)
    return dict(any_hit=any_hit,first=first,later_only=any_hit-first,
                uncovered=sum(r['covered']==0 for r in pos))


def run(out):
    roster,splits=split_plan()
    ctrl=assign(splits[0][3])
    out.mkdir(parents=True,exist_ok=False)
    cache=inputs(roster)
    ref=DEFAULT/'comparison.json'
    raw.write_json(out/'protocol.json',dict(reference=raw.sha256(ref),folds=splits,controls=ctrl,
                   estimator='kernel logistic regression',training='Re-DID only',manual_labels_added=False))
    for i,(train,dev,held,controls) in enumerate(splits):
        if set(train+dev)&set(held+controls) or set(train)&set(dev):
            raise ValueError('Group leakage')
        model=fit(cache,train)
        data,scores=predict(cache,dev,model)
        choice,_=raw.select(data,scores,max_alarms=0)
        with (out/f'fold{i}.pt').open('xb') as f:
            torch.save(dict(model=model,choice=choice),f)
        print('Frozen',i,choice['timely'],flush=True)
    prior=raw.read(ref)
    records=prior['records']['V1']
    new=[]
    folds=[]
    for i,(train,dev,held,controls) in enumerate(splits):
        state=torch.load(out/f'fold{i}.pt',map_location='cpu',weights_only=True)
        if state['model']['keys']!=train:
            raise ValueError('Incorrect fold')
        data,scores=predict(cache,held+controls,state['model'])
        full,rows=raw.evaluate(data,scores,state['choice']['level'])
        validate(rows,roster,held+controls)
        selected=[dict(r,fold=i) for r in rows if r['source'] in held+ctrl[i]]
        v=[r for r in records if r['fold']==i]
        for sample in [v,selected]:
            validate(sample,roster,held+ctrl[i])
        new.extend(selected)
        folds.append(dict(fold=i,V1=aggregate(v),candidate=aggregate(selected),all_controls=full))
    result={}
    for name,rr in [('V1',records),('candidate',new)]:
        stats=aggregate(rr)
        for k,value in recount(rr,splits,roster).items():
            if not math.isclose(value,stats[k]):
                raise ValueError('Count mismatch')
            if name=='V1' and not math.isclose(value,prior['summary']['V1'][k]):
                raise ValueError('V1 archive mismatch')
        result[name]=dict(stats=stats,diagnosis=diagnosis(rr))
    result['candidate']['mean_rate_same_controls']=sum(f['all_controls']['per_hour'] for f in folds)/5
    result['V1']['mean_rate_same_controls']=prior['summary']['V1']['mean_rate_same_controls']
    print(result,flush=True)
    raw.write_json(out/'comparison.json',dict(summary=result,folds=folds,records=new,previously_examined=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'kernel_cv')
    torch.set_num_threads(2)
    run(parser.parse_args().out)
