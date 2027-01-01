"""Exploratory test of frozen text contrasts and supervised temporal changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.semantic_frames import WEIGHTS,ROOT,HASHES,REV,session,frame_numbers,write_json,sha256
from src.interval_transfer import b,raw,train,score
from src.forecast_pilot import history

OUT=ROOT/'study'
PAIRS=[
    ('two people about to have a physical fight','two people having a friendly conversation'),
    ('two people facing each other aggressively','two people standing calmly together'),
    ('one person rushing towards another person','people walking past each other'),
    ('two people arguing and gesturing angrily','friends greeting one another'),
    ('a violent physical confrontation','people dancing together'),
    ('people getting ready to fight','a peaceful scene with people walking around'),
    ('one person confronting another person','a person walking alone'),
    ('a fight between two people','people playing sports together'),
    ('two people about to collide','people standing far apart'),
    ('an angry crowd surrounding an argument','a crowd moving peacefully'),
]
TEMPLATES=['a photo of {}.', 'a surveillance video frame of {}.']
MODES=['static','change','learned','interval']


def axes():
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(WEIGHTS/'tokenizer.json'))
    model=session('text')
    def encode(phrase):
        vecs=[]
        for template in TEMPLATES:
            ids=tokenizer.encode(template.format(phrase)).ids
            assert ids[0]==49406 and ids[-1]==49407 and len(ids)<=77
            v=model.run(None,{'input_ids':np.array([ids],dtype=np.int64)})[0]
            vecs.append(F.normalize(torch.tensor(v,dtype=torch.double))[0])
        return F.normalize(torch.stack(vecs).mean(0),dim=0)
    return torch.stack([encode(a)-encode(b_) for a,b_ in PAIRS])


def temporal(z):
    fast=.55*z+.3*history(z,1)+.15*history(z,2)
    past=torch.stack([history(z,t) for t in range(2,10)]).mean(0)
    return torch.cat((fast,fast-past,fast-history(fast,2)),dim=1)


def load(rows,hashes,directions,keys):
    cache,bank={},{}
    for r in rows:
        k=r['key']
        if k not in keys:
            continue
        p=ROOT/(k+'.npz')
        if sha256(p)!=hashes[k]:
            raise ValueError('Cache mismatch')
        with np.load(p,allow_pickle=False) as a:
            if str(a['model'])!=HASHES['vision'] or str(a['source'])!=r['digest']:
                raise ValueError('Identity mismatch')
            if not np.array_equal(a['idx'],frame_numbers(r['times'],float(a['fps']))):
                raise ValueError('Frame mismatch')
            x=torch.from_numpy(a['x']).double()
        if len(x)!=len(r['times']) or max(r['times'])>=r['end'] or not torch.isfinite(x).all():
            raise ValueError('Noncausal sample')
        records=[dict(t_s=t,segment_id=0) for t in r['times']]
        c=dict(video_id=k,start=r['start'],end=r['end'],records=records)
        cache[k]=(c,list(range(len(x))),x,r['label'])
        bank[k]=temporal(100*F.normalize(x)@directions.T)
    if set(keys)!=set(cache):
        raise ValueError('Missing cache')
    return cache,bank


def head(cache,bank,fit,mode):
    if mode in ('learned','interval'):
        # The transfer trainer's third positive group is absent by design.
        return train(cache,bank,fit,'window' if mode=='learned' else 'interval')
    width=len(PAIRS)
    beta=torch.zeros(width*3,dtype=torch.double)
    beta[:width]=1./width
    if mode=='change':
        beta[width:2*width]=1./width
    return dict(train=[],centre=torch.zeros_like(beta),beta=beta,bias=0.)


def calibrate(data,scores):
    # Exact first-crossing grid for the shared research replay on continuous clips.
    cs,labels=data
    strengths=[]
    for c,s in zip(cs,scores,strict=True):
        smooth=np.array(s,dtype=float)
        for i in range(1,len(s)):
            smooth[i]=(smooth[i]+smooth[i-1])/2
        pooled=np.median(np.lib.stride_tricks.sliding_window_view(smooth,3),axis=1)
        lead=labels[c['video_id']]['contact_s']
        times=np.array([r['t_s'] for r in c['records'][2:]])
        if np.any(np.diff(times)>1.):
            raise ValueError('Temporal discontinuity')
        strengths.append((pooled,None if lead is None else lead-times))
    low=float(np.nextafter(max(max(s) for s,t in strengths if t is None),np.inf))
    levels=np.unique(np.concatenate([[low]]+[s[s>=low] for s,t in strengths if t is not None]))
    quality=[]
    for level in levels:
        leads=[t[np.argmax(s>=level)] for s,t in strengths if t is not None and np.any(s>=level)]
        timely=sum(1<=t<=3 for t in leads)
        robust=sum(1.1<=t<=2.9 for t in leads)
        quality.append((timely,robust,-len(leads) if timely else 0,-float(level)))
    chosen=max(quality)
    level=-chosen[-1]
    stats,_=raw.evaluate(data,scores,level)
    if stats['false_alarms'] or stats['timely']!=chosen[0]:
        raise ValueError('Development selection differs from replay')
    return level,stats


def run(out):
    rows=raw.read(ROOT/'frames.json')
    hashes=raw.read(ROOT/'hashes.json')
    roster,splits=b.split_plan()
    controls=b.assign(splits[0][3])
    by_role=lambda name:sorted(r['key'] for r in rows if r['role']==name)
    tr,dv,extra=map(by_role,('train','dev','extra'))
    extra=sorted(extra,key=b.P.order)
    if list(map(len,(tr,dv,extra)))!=[23,7,9] or len(set(r['digest'] for r in rows))!=85:
        raise ValueError('Roster mismatch')
    out.mkdir(parents=True,exist_ok=False)
    reference=Path('outputs/interval_normal_20261219/all_variants_recount.json')
    write_json(out/'plan.json',dict(revision=REV,pairs=PAIRS,templates=TEMPLATES,folds=splits,
        controls=controls,fit_extra=tr,dev_extra=dv,extra=extra,manual_labels=False,script=sha256(Path(__file__)),
        model=HASHES,features=sha256(ROOT/'hashes.json'),reference=sha256(reference),modes=MODES))
    directions=axes()
    torch.save(directions,out/'axes.pt')
    for i,(fit,dev,held,ctrl) in enumerate(splits):
        fit=fit+tr
        dev=dev+dv
        if set(fit)&set(dev) or set(fit+dev)&set(held+ctrl+extra):
            raise ValueError('Overlap')
        cache,bank=load(rows,hashes,directions,fit+dev)
        for name in MODES:
            m=head(cache,bank,fit,name)
            m['level'],m['dev']=calibrate(*score(cache,bank,dev,m))
            print(i,name,m['dev']['timely'],round(m['level'],4),flush=True)
            torch.save(m,out/f'{name}{i}.pt')
    ref=raw.read(b.DEFAULT/'comparison.json')['records']['V1']
    main={'V1':ref,**{n:[] for n in MODES}}
    additional={'V1':raw.read(reference)['V1']['extra_rows'],**{n:[] for n in MODES}}
    for i,(_,_,held,ctrl) in enumerate(splits):
        keys=held+controls[i]
        more=extra[i::5]
        cache,bank=load(rows,hashes,directions,keys+more)
        for name in MODES:
            m=torch.load(out/f'{name}{i}.pt',weights_only=True,map_location='cpu')
            data,scores=score(cache,bank,keys+more,m)
            _,rr=raw.evaluate(data,scores,m['level'])
            for row in rr:
                (additional if row['source'] in more else main)[name].append(dict(row,fold=i))
        for name in main:
            b.validate([r for r in main[name] if r['fold']==i],roster,keys)
            if sorted(r['source'] for r in additional[name] if r['fold']==i)!=sorted(more):
                raise ValueError('Extra assignment drift')
    result={}
    for name,rr in main.items():
        stats=b.aggregate(rr)
        for k,v in b.recount(rr,splits,roster).items():
            if abs(stats[k]-v)>1e-6:
                raise ValueError('Count mismatch')
        seconds=sum(r['end_s']-r['start_s'] for r in additional[name])
        alarms=sum(len(r['warnings']) for r in additional[name])
        result[name]=dict(**stats,extra_seconds=seconds,extra_alarms=alarms,extra_fah=3600*alarms/seconds)
        print(name,stats['timely'],stats['premature'],stats['false_alarms'],alarms)
    write_json(out/'comparison.json',dict(summary=result,records=main,additional=additional,exploratory=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    torch.set_num_threads(3)
    run(parser.parse_args().out)
