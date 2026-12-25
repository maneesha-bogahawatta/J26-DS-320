"""Exploratory paired replay of two frozen out-of-fold alarm streams."""
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from src.semantic_pilot import ROOT,OUT,raw,b,write_json,sha256
from src.interval_recount import NORMAL,DEFAULT


def merge(left,right,allow,cooldown=5.):
    seen=[]
    for t in sorted(set(left+right)):
        if (not seen or t-seen[-1]>=cooldown-1e-9) and allow(t):
            seen.append(t)
    return seen


def smooth(x):
    cum=torch.cat([x.new_zeros(1,x.size(1)),x.cumsum(0)])
    idx=torch.arange(1,len(x)+1)
    return F.normalize(cum[idx]-cum[(idx-5).clamp_min(0)])


def library(keys,frames,rows):
    prototypes=[]
    for k in keys:
        c=rows[k]
        t=c['label']['contact_s']
        if t is not None:
            idx=[i for i,v in enumerate(c['times']) if 1<=t-v<=3]
        else:
            idx=list(range(len(c['times'])))
        if not idx:
            raise ValueError('Empty reference')
        # Equal source weight and one prototype per source.
        prototypes.append(F.normalize(frames[k][idx].mean(0),dim=0))
    return torch.stack(prototypes)


def context_score(x,positive,negative):
    def affinity(p):
        return (x@p.T).topk(3,dim=1).values.mean(1)
    return affinity(positive)-affinity(negative)


def gate(times,values,cut,t):
    i=np.searchsorted(times,t,side='right')-1
    return bool(i>=0 and t-times[i]<=.41 and values[i]>cut)


def row_for(r,q,warnings):
    for field in ('source','start_s','end_s','contact_s','fold'):
        if r[field]!=q[field]:
            raise ValueError('Different '+field)
    hit=None
    safe=None
    off=len(warnings)
    if r['contact_s'] is not None:
        leads=[r['contact_s']-t for t in warnings]
        hit=any(1<=t<=3 for t in leads)
        eps=r['frame_interval_s']
        safe=any(1+eps<=t<=3-eps for t in leads)
        off=sum(not 1<=t<=3 for t in leads)
    return dict(r,warnings=warnings,hit=hit,conservative_hit=safe,off_window_warnings=off)


def run():
    plan=raw.read(OUT/'plan.json')
    roster,splits=b.split_plan()
    rows={r['key']:r for r in raw.read(ROOT/'frames.json')}
    hashes=raw.read(ROOT/'hashes.json')
    images={}
    for k,r in rows.items():
        path=ROOT/(k+'.npz')
        if sha256(path)!=hashes[k]:
            raise ValueError('Cache drift')
        with np.load(path,allow_pickle=False) as f:
            images[k]=smooth(F.normalize(torch.tensor(f['x'],dtype=torch.double)))
    sem=raw.read(OUT/'comparison.json')
    other=raw.read(NORMAL/'all_variants_recount.json')
    j=raw.read(DEFAULT/'comparison.json')['records']['interval']
    ext=other['interval_transfer_20261219_interval']['extra_rows']
    a={r['source']:r for r in j+ext}
    c={r['source']:r for r in sem['records']['interval']+sem['additional']['interval']}
    if set(a)!=set(c) or len(a)!=53 or plan['folds']!=splits:
        raise ValueError('Unpaired roster')
    modes=['union','nearest','dev_guard']
    merged={n:[] for n in modes}
    cuts=[]
    for i,(fit,dev,held,controls) in enumerate(splits):
        pos=[k for k in fit if roster[k]['onset'] is not None]
        neg=[k for k in fit if k not in pos]+plan['fit_extra']
        validate=[k for k in dev if roster[k]['onset'] is None]+plan['dev_extra']
        keys=[k for k in a if a[k]['fold']==i]
        if set(pos+neg+dev+validate)&set(keys):
            raise ValueError('Overlap')
        p,n=library(pos,images,rows),library(neg,images,rows)
        ceiling=max(context_score(images[k],p,n).max().item() for k in validate)
        cuts.append(ceiling)
        for k in keys:
            values=context_score(images[k],p,n).numpy()
            for name,cut in zip(modes,[-np.inf,0.,ceiling]):
                allow=lambda t:name=='union' or gate(rows[k]['times'],values,cut,t)
                times=merge(a[k]['warnings'],c[k]['warnings'],allow)
                merged[name].append(row_for(a[k],c[k],times))
    summaries={}
    for name,rr in merged.items():
        main=[r for r in rr if r['source'] in roster]
        extra=[r for r in rr if r['source'] not in roster]
        s=b.aggregate(main)
        for key,value in b.recount(main,splits,roster).items():
            if abs(s[key]-value)>1e-6:
                raise ValueError('Recount mismatch')
        seconds=sum(r['end_s']-r['start_s'] for r in extra)
        count=sum(len(r['warnings']) for r in extra)
        if len(extra)!=9 or abs(seconds-1904)>1e-6:
            raise ValueError('Exposure mismatch')
        summaries[name]=dict(**s,extra_seconds=seconds,extra_alarms=count,extra_fah=count*3600/seconds)
        print(name,s['timely'],s['premature'],s['safe_first'],s['false_alarms'],count)
    write_json(ROOT/'union.json',dict(summary=summaries,records=merged,dev_cut=cuts,post_hoc=True))


if __name__=='__main__':
    torch.set_num_threads(3)
    run()
