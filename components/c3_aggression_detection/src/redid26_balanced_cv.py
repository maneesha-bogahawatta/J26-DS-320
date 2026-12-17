"""Offline matched Kernel experiment with additional training-partition controls."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from src import redid26_kernel_cv as base

P,raw=base.P,base.raw
PREVIOUS=base.ROOT/'kernel_cv'
DEFAULT=base.ROOT/'balanced_cv'


def extra_controls(cache):
    contexts,d,e=base.study.bundle(P.BASE,'colab_bundle/gpu_inputs','cpu128_embeddings')
    if raw.read(P.SOURCE)['locked_manifest_sha256']!=raw.sha256(P.LOCKED):
        raise ValueError('Changed UBI partition')
    allowed={r['video_id']:r for r in P.load_locked(P.LOCKED) if r['split']=='train'}
    extras={'fit':[],'dev':[]}
    groups={v[0]['group'] for v in cache.values()}
    for c in contexts:
        k=c['video_id']
        if not k.startswith('n_') or c['role'] not in extras:
            continue
        r=allowed[k]
        if (json.loads(r['intervals']) or c['onset'] is not None or
                c['group']!=r['leakage_group'] or c['group'] in groups or k in cache):
            raise ValueError('Invalid supplemental data')
        groups.add(c['group'])
        idx,x=P.features_for(c,d,e,pose=False)
        cache[k]=(c,idx,torch.from_numpy(x).double(),
                  dict(contact_s=None,frame_interval_s=0.,kind='ubi_train_control'))
        extras[c['role']].append(k)
    if [len(extras[k]) for k in ('fit','dev')]!=[23,7]:
        raise ValueError('Unexpected control counts')
    return extras


def fit(cache,keys,penalty):
    chunks=[]
    for k in keys:
        c,indices,x,label=cache[k]
        t=label['contact_s']
        y=[P.target(t-c['records'][j]['t_s']) if t is not None else 0 for j in indices]
        pieces=[]
        for cls in (0,1):
            z=x[[i for i,v in enumerate(y) if v==cls]]
            if len(z):
                pieces.append((cls,z))
        chunks.append(pieces)
    groups=[[],[],[]]
    pairs=[]
    offset=0
    for pieces in chunks:
        spans={}
        for cls,z in pieces:
            spans[cls]=torch.arange(offset,offset+len(z))
            offset+=len(z)
        if len(spans)==2:
            pairs.append((spans[1],spans[0]))
        for cls,idx in spans.items():
            groups[0 if cls==1 else 1 if len(spans)==2 else 2].append(idx)
    if not all(groups) or not pairs:
        raise ValueError('Missing class or paired sources')
    x=base.features(torch.cat([z for parts in chunks for _,z in parts]))
    w=x.new_zeros(len(x))
    y=x.new_zeros(len(x))
    for category,(indices,mass) in enumerate(zip(groups,(.5,.2,.3))):
        for idx in indices:
            w[idx]=mass/(len(indices)*len(idx))
            y[idx]=float(category==0)
    pos,neg=[],[]
    for a,b in pairs:
        pos.extend(a.repeat_interleave(len(b)).tolist())
        neg.extend(b.repeat(len(a)).tolist())
    gram=base.kernel(x,x)
    alpha=x.new_zeros(len(x),requires_grad=True)
    bias=x.new_zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([alpha,bias],max_iter=90,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        s=gram@alpha
        loss=F.binary_cross_entropy_with_logits(s+bias,y,weight=w,reduction='sum')
        loss=loss+.5*F.softplus(s[neg]-s[pos]).mean()+penalty*alpha.dot(s)
        loss.backward()
        return loss
    opt.step(closure)
    if not torch.isfinite(alpha).all() or not torch.isfinite(bias):
        raise ValueError('Nonfinite model')
    return dict(x=x,a=alpha.detach(),bias=bias.detach(),keys=keys)


def train_fold(cache,train,dev,held,controls,extra,path,data_only=False):
    training=train+extra['fit']
    validation=dev+extra['dev']
    all_keys=training+validation+held+controls
    if len(set(all_keys))!=len(all_keys):
        raise ValueError('Source overlap')
    if data_only:
        model=base.fit(cache,training)
        data,scores=base.predict(cache,validation,model)
        choice,_=raw.select(data,scores,max_alarms=0)
        with path.open('xb') as f:
            torch.save(dict(model=model,choice=choice,dev=validation,trials=[choice]),f)
        print('Data only',path.name,choice['timely'],flush=True)
        return
    choices=[]
    candidates=[]
    for penalty in (.0005,.002,.008):
        model=fit(cache,training,penalty)
        data,scores=base.predict(cache,validation,model)
        _,grid=raw.select(data,scores,max_alarms=0)
        valid=[r for r in grid if r['false_alarms']==0]
        best=max(valid,key=lambda r:(r['timely'],r['stable'],-r['premature']-r['late'],r['level']))
        choices.append(dict(penalty=penalty,**best))
        candidates.append(model)
    i=max(range(len(choices)),key=lambda j:(choices[j]['timely'],choices[j]['stable'],
          -choices[j]['premature']-choices[j]['late'],choices[j]['penalty']))
    with path.open('xb') as f:
        torch.save(dict(model=candidates[i],choice=choices[i],dev=validation,trials=choices),f)
    print('Frozen',path.name,choices[i]['timely'],flush=True)


def run(out,data_only=False):
    roster,splits=base.split_plan()
    ctrl=base.assign(splits[0][3])
    cache=base.inputs(roster)
    extras=extra_controls(cache)
    out.mkdir(parents=True,exist_ok=False)
    refs={'V1':base.DEFAULT/'comparison.json','Kernel':PREVIOUS/'comparison.json'}
    hashes={name:raw.sha256(path) for name,path in refs.items()}
    raw.write_json(out/'protocol.json',dict(folds=splits,controls=ctrl,extra=extras,
        reference=hashes,penalties=[.001] if data_only else [.0005,.002,.008],
        data_only=data_only,manual_annotations=False))
    for i,split in enumerate(splits):
        train_fold(cache,*split,extras,out/f'fold{i}.pt',data_only)
    if any(raw.sha256(path)!=hashes[name] for name,path in refs.items()):
        raise ValueError('Reference changed')
    v1=raw.read(refs['V1'])
    kernel=raw.read(refs['Kernel'])
    records={'V1':v1['records']['V1'],'Kernel':kernel['records'],'Balanced':[]}
    folds=[]
    for i,(train,dev,held,controls) in enumerate(splits):
        state=torch.load(out/f'fold{i}.pt',map_location='cpu',weights_only=True)
        if state['model']['keys']!=train+extras['fit'] or state['dev']!=dev+extras['dev']:
            raise ValueError('Changed partition')
        data,scores=base.predict(cache,held+controls,state['model'])
        stats,rows=raw.evaluate(data,scores,state['choice']['level'])
        base.validate(rows,roster,held+controls)
        records['Balanced'].extend(dict(r,fold=i) for r in rows if r['source'] in held+ctrl[i])
        report={'fold':i,'all_controls':stats}
        for name,rr in records.items():
            chosen=[r for r in rr if r['fold']==i]
            base.validate(chosen,roster,held+ctrl[i])
            report[name]=base.aggregate(chosen)
        folds.append(report)
    summary={}
    for name,rr in records.items():
        stats=base.aggregate(rr)
        for k,value in base.recount(rr,splits,roster).items():
            if not math.isclose(value,stats[k]):
                raise ValueError('Recount mismatch')
        summary[name]=dict(stats=stats,diagnosis=base.diagnosis(rr))
    summary['Balanced']['mean_rate_same_controls']=sum(f['all_controls']['per_hour'] for f in folds)/5
    raw.write_json(out/'comparison.json',dict(summary=summary,folds=folds,records=records['Balanced'],
                   previously_examined=True,data_only=data_only))
    print(summary['Balanced'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    parser.add_argument('--data-only',action='store_true')
    torch.set_num_threads(2)
    args=parser.parse_args()
    run(args.out or (base.ROOT/'kernel_extra_cv' if args.data_only else DEFAULT),args.data_only)
