"""Within-recording timing contrasts. Admission tests and standalone streaming scores."""
import argparse
import torch
from torch.nn import functional as F
import numpy as np

from src import approach_forecast as base, approach_audit as audit, approach_dual as dual
from src import teacher_replay, local_flow as flow, local_flow_extra as extra
from src.foundation_io import sha256,write_json

ROOT=flow.OUT/'trial'
MODES=('motion','visual','joint')
RAW=base.raw
PRIMARY='joint_veto'


def dynamics(x):
    """Two-sample peak, compared with a preceding history of up to ten decisions."""
    if len(x)==0:
        raise ValueError('No observation')
    t=torch.arange(len(x))
    peak=torch.maximum(x,x[(t-1).clamp_min(0)])
    recent=(t-1).clamp_min(0)
    integral=torch.cat([torch.zeros_like(x[:1]),x.cumsum(0)])
    previous=(integral[recent]-integral[(recent-10).clamp_min(0)])/recent.clamp(1,10)[:,None]
    diff=peak-previous
    diff[:2]=0.
    return torch.cat([peak,diff],1)


def representation(semantic,local,mode):
    if mode=='motion':
        return local
    if mode=='visual':
        return semantic
    if mode!='joint':
        raise ValueError(mode)
    # Interaction terms require contemporaneous human movement and image change.
    cue=local[:,[1,2,3,7,8,9]]
    return torch.cat([local,semantic,cue*semantic[:,0:1],cue*semantic[:,1:2]],1)


def load_one(k,folder,hashes,c,source):
    p=folder/(k+'.npz')
    if sha256(p)!=hashes[k]:
        raise ValueError('Input drift '+k)
    with np.load(p,allow_pickle=False) as z:
        x=torch.from_numpy(z['features']).double()
        if (str(z['source'] if 'source' in z else z['digest'])!=source
            or not np.array_equal(z['times'],[r['t_s'] for r in c['records']])
            or x.shape!=(len(c['records']),len(flow.FIELDS)) or not torch.isfinite(x).all()):
            raise ValueError('Clock, source or shape mismatch '+k)
    return torch.cat([dynamics(x[sl]) for sl in base.across_segments(c)])


def fit_head(keys,cache,bank):
    """Conditional logistic comparisons with equal contribution per recording."""
    parts,positives,normal=[],[],[]
    for k in keys:
        c,_,_,label=cache[k]
        t=label['contact_s']
        x=bank[k]
        if t is None:
            normal.append(x)
            continue
        lead=x.new_tensor([t-r['t_s'] for r in c['records']])
        pos=x[(lead>=1.2)&(lead<=3)]
        early=x[lead>3.]
        if not len(pos) or not len(early):
            raise ValueError('Unusable onset history')
        positives.append(pos)
        parts.append((pos[:,None]-early[None]).reshape(-1,x.shape[1]))
    # Prefer a target to its own earlier history. Also separate target evidence
    # from hard moments in other negative recordings, equally weighted by source.
    X=torch.cat(parts)
    weights=torch.cat([x.new_full((len(x),),1./(len(parts)*len(x))) for x in parts])
    P=torch.stack([x.mean(0) for x in positives])
    N=torch.cat(normal)
    w=X.new_zeros(X.shape[1],requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=80,line_search_fn='strong_wolfe')
    def hard(x):
        return (torch.logsumexp(4*x,0)-np.log(len(x)))/4
    def closure():
        opt.zero_grad()
        same=weights@F.softplus(1.-X@w)
        negative=torch.stack([hard(v) for v in (N@w).split(list(map(len,normal)))])
        other=F.softplus(1.+negative[None]-((P@w)[:,None])).mean()
        loss=same+other+.025*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    w=w.detach()
    # Gate against the midpoint of the typical positive and normal scores.
    hi=(P@w).median()
    lo=torch.stack([(v@w).median() for v in normal]).median()
    return dict(train=keys,beta=w,bias=-(hi+lo)/2.,centre=torch.zeros_like(w))


def infer(m,keys,cache,visual,local):
    bank={}
    for k in keys:
        semantic=torch.cat([base.innovations(visual[k][sl],m['axes']) for sl in base.across_segments(cache[k][0])])
        bank[k]=representation(semantic,local[k],m['mode'])
    return base.it.score(cache,bank,keys,m)


def veto(times,values,segments,warnings):
    if len(times)!=len(values) or len(segments)!=len(times):
        raise ValueError('Unpaired inputs')
    result=[]
    for t in warnings:
        i=np.searchsorted(times,t)
        if i==len(times) or times[i]!=t:
            raise ValueError('Unknown warning timestamp')
        # Look back one step to accommodate original two-of-three confirmation.
        start=i-1 if i>0 and segments[i-1]==segments[i] and times[i]-times[i-1]<=.65 else i
        if max(values[start:i+1])>.5:
            result.append(t)
    return result


def score(m,keys,cache,visual,local,proposals):
    data,scores=infer(m,keys,cache,visual,local)
    _,rows=RAW.evaluate(data,scores,m['level'])
    gated=[]
    for k,r,s in zip(keys,rows,scores,strict=True):
        records=cache[k][0]['records']
        times=[t['t_s'] for t in records]
        keep=veto(times,s,[t['segment_id'] for t in records],proposals[k])
        if k!=r['source']:
            raise ValueError('Wrong output key')
        gated.append(teacher_replay.replay_row(dict(r,fold=0),[keep],lambda t:True))
    return {m['mode']:rows,m['mode']+'_veto':gated}


def prepare(training):
    plan,roster,cache,proxy,visual,_,text=base.load_data()
    required={k for i in range(5) for split in base.dt.partitions(plan,i)[:2] for k in split}
    if training:
        hashes={k:sha256(flow.OUT/(k+'.npz')) for k in required}
    else:
        hashes=RAW.read(flow.OUT/'hashes.json')
    ref=RAW.read(base.inputs.OUT/'hashes.json')
    local={k:load_one(k,flow.OUT,hashes,cache[k][0],ref[k]) for k in hashes}
    protocol=dict(primary=PRIMARY,script=sha256(__file__),flow=sha256(flow.__file__),modes=list(MODES),
        v1_dual=sha256(dual.OUT/'results.json'),plan=plan,fitting_hashes={k:hashes[k] for k in required},
        post_hoc=True,new_manual_labels=False,extra_used_for_training=False,external_fold=0)
    return protocol,roster,cache,proxy,visual,local,text


def fit():
    protocol,_,cache,_,visual,local,text=prepare(True)
    ROOT.mkdir(exist_ok=False,parents=True)
    write_json(ROOT/'protocol.json',protocol)
    for i in range(5):
        keys,dev,_=base.dt.partitions(protocol['plan'],i)
        used,axes,sem=base.fitting_bank(keys,cache,visual,local,text)
        for mode in MODES:
            x={k:representation(sem[k],local[k],mode) for k in keys}
            m=dict(**fit_head(keys,cache,x),mode=mode,axes=axes,dev=dev,used=used)
            m['level'],m['dev_stats']=base.calibrate(*infer(m,dev,cache,visual,local))
            torch.save(m,ROOT/f'{mode}{i}.pt')
            print(i,mode,m['dev_stats']['timely'],flush=True)
    write_json(ROOT/'frozen.json',{p.name:sha256(p) for p in ROOT.glob('*.pt')})


def additional(cache,visual,local):
    reference=RAW.read(extra.ROOT/'plan.json')
    if reference['flow']!=sha256(flow.__file__) or reference['reference']!=sha256(extra.extra.OUT/'protocol.json'):
        raise ValueError('External cohort drift')
    hashes=RAW.read(extra.ROOT/'hashes.json')
    rows=RAW.read(extra.extra.OUT/'protocol.json')['inputs']
    ids=[]
    for r in rows:
        k=r['key']
        if k in cache:
            raise ValueError('Repeated source')
        with np.load(extra.ROOT/(k+'.npz'),allow_pickle=False) as d:
            segments=d['segment']
        with np.load(extra.extra.OUT/(k+'.npz'),allow_pickle=False) as d:
            if str(d['source'])!=r['digest'] or not np.array_equal(d['times'],r['times']):
                raise ValueError('Additional CLIP input mismatch')
            x=torch.from_numpy(d['x']).double()
        c=dict(video_id=k,start=r['start'],end=r['end'],
               records=[dict(t_s=t,segment_id=int(s)) for t,s in zip(r['times'],segments,strict=True)])
        cache[k]=(c,list(range(len(x))),x,dict(kind='validation_normal',contact_s=None,frame_interval_s=0.))
        visual[k]=F.normalize(x)
        local[k]=load_one(k,extra.ROOT,hashes,c,r['digest'])
        ids.append(k)
    return ids


def evaluate():
    protocol,roster,cache,proxy,visual,local,_=prepare(False)
    if protocol!=RAW.read(ROOT/'protocol.json'):
        raise ValueError('Protocol changed')
    hashes=RAW.read(ROOT/'frozen.json')
    plan=protocol['plan']
    more=additional(cache,visual,local)
    dual_data=RAW.read(dual.OUT/'results.json')
    proposals={r['source']:r['warnings'] for r in dual_data['records']['rise']+dual_data['proxy_rows']['rise']}
    extra_rows=RAW.read(extra.extra.OUT/'results.json')['records']
    proposals.update({r['source']:r['rise'] for r in extra_rows})
    if len(proposals)!=53+23+29:
        raise ValueError('Missing proposal stream')
    main,transfer,controls={},{},{}
    for i in range(5):
        fit_ids,dev,test=base.dt.partitions(plan,i)
        for mode in MODES:
            path=ROOT/f'{mode}{i}.pt'
            if sha256(path)!=hashes[path.name]:
                raise ValueError('Model drift')
            m=torch.load(path,map_location='cpu',weights_only=True)
            if m['train']!=fit_ids or m['dev']!=dev or set(m['used'])-set(fit_ids):
                raise ValueError('Partition mismatch')
            keys=test+(proxy+more if i==0 else [])
            if set(keys)&set(fit_ids+dev):
                raise ValueError('Source overlap')
            for name,rows in score(m,keys,cache,visual,local,proposals).items():
                for r in rows:
                    k=r['source']
                    dest=main if k in test else transfer if k in proxy else controls
                    dest.setdefault(name,[]).append(dict(r,fold=i))
    v1=RAW.read(base.OUT/'results.json')['records']['V1']
    main.update(V1=v1,rise=dual_data['records']['rise'])
    stats={k:base.dt.audit(v,plan,roster) for k,v in main.items()}
    reference={r['source'] for r in v1 if audit.outcome(r)=='timely'}
    paired={k:audit.first_stats(v,reference) for k,v in main.items()}
    proxy_stats={k:RAW.summarize(v) for k,v in transfer.items()}
    for rows in transfer.values():
        for r in rows:
            r['action_start_proxy_s']=r.pop('contact_s')
    extra_stats={}
    for name,rows in controls.items():
        sec=sum(r['end_s']-r['start_s'] for r in rows)
        count=sum(len(r['warnings']) for r in rows)
        if len(rows)!=29 or abs(sec-1064.)>1e-6:
            raise ValueError('Exposure drift')
        extra_stats[name]=dict(seconds=sec,count=count,per_hour=3600*count/sec)
        s=stats[name]
        print(name,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],
              count,proxy_stats[name]['timely'],proxy_stats[name]['false_alarms'])
    write_json(ROOT/'results.json',dict(summary=stats,records=main,paired=paired,additional=controls,
        extra_stats=extra_stats,proxy_stats=proxy_stats,transfer=transfer,verified_transfer_contact=None))


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['fit','evaluate'])
    fit() if p.parse_args().stage=='fit' else evaluate()
