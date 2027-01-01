"""Fold-held first warnings and frozen UCF proxy replay with CLIP peers."""
from pathlib import Path
import numpy as np
import torch
from src import peer_warning as pw, consensus_external as ext
from src.foundation_io import sha256,write_json

u=ext.c.u
tr,rec,read=u.tr,u.rec,u.read
OUT=Path('outputs/peer_warning_v1')
MODES=('normal_only','self_allowed','peer_peak')


def external():
    expected={r['key']:r['hash'] for r in read(ext.OUT/'results.json')}
    for row in read(ext.OUT/'plan.json')['rows']:
        k=row['key']
        path=ext.OUT/(k+'.npz')
        if sha256(path)!=expected[k]:
            raise ValueError('External cache drift')
        with np.load(path) as z:
            t=(z['ids']/row['fps']).tolist()
            if max(t)>=row['onset'] or str(z['digest'])!=row['digest']:
                raise ValueError('Invalid external prefix')
            yield k,(tr.features(torch.from_numpy(z['x']),z['segments'].tolist(),t),t,row['onset'])


def extras():
    result={}
    for k,h in read(tr.n.ns.OUT/'receipt.json').items():
        path=tr.n.ns.OUT/(k+'.npz')
        if sha256(path)!=h:
            raise ValueError('Extra normal drift')
        with np.load(path) as z:
            result[k]=[tr.features(torch.from_numpy(x),[0]*len(x),np.arange(len(x))*.4) for x in z.values()]
    return result


def training(cache,train,labels,bank,additional):
    proto={}
    for k in train:
        if labels[k] is not None:
            p=pw.prototype(cache[k],bank[k][1],labels[k])
            if p is not None:
                proto[k]=p
    positives={False:[],True:[]}
    rivals=[]
    for k in train:
        if labels[k] is None:
            parts=[pw.features(part,proto) for part in [cache[k]]+additional.get(k,[])]
            # The first tick of each section is always marked unusable.
            x,valid=[torch.cat(q) for q in zip(*parts)]
            if valid.any():
                rivals.append((x,valid))
        elif k in proto:
            early,target=pw.masks(bank[k][1],labels[k])
            for omit in (False,True):
                x,v=pw.features(cache[k],proto,k if omit else None)
                if (v&target).any():
                    positives[omit].append((x,v,early,target))
    return proto,positives,rivals


def diagnostic(scores,t,c):
    before,target=pw.masks(t,c)
    p,q=scores[target & torch.isfinite(scores)],scores[before & torch.isfinite(scores)]
    if not len(p) or not len(q):
        return None
    d=p[:,None]-q[None,:]
    return dict(rank=float(((d>0).double()+.5*(d==0)).mean()),gap=float(p.max()-q.max()))


def run():
    torch.set_num_threads(1)
    reference=u.OUT/'events.json'
    write_json(OUT/'plan.json',dict(code=sha256(__file__),model=sha256(pw.__file__),
        reference=sha256(reference),external=sha256(ext.OUT/'results.json'),modes=MODES,
        primary='peer_peak',external_fold=0,cutoff='max train + dev normal',first=True,development=True))
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache=u.features(bank)
    additional=extras()
    rows=[{k:r[k] for k in ('key','fold','assigned','contact','V1','motion_only_guard')} for r in read(reference)]
    proxy=[]
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        if (set(train)&set(dev+held) or set(dev)&set(held) or set(additional)-set(train)
            or any(labels[k] is not None for k in additional) or train!=tr.pc.states(i)[1]['train']):
            raise ValueError('Split drift')
        proto,pos,neg=training(cache,train,labels,bank,additional)
        normal=neg+[pw.features(cache[k],proto) for k in dev if labels[k] is None]
        weights={n:pw.fit(pos[n!='self_allowed'],neg,n!='normal_only') for n in MODES}
        levels={n:max(float(pw.scores(x,v,w).max()) for x,v in normal) for n,w in weights.items()}
        if not np.isfinite(list(levels.values())).all():
            raise ValueError('Calibration failure')
        write_json(OUT/f'fold{i}.json',dict(train=train,dev=dev,positive_rows=len(pos[True]),normal=len(neg),
            prototypes={k:p.tolist() for k,p in proto.items()},weights={k:w.tolist() for k,w in weights.items()},
            levels=levels))
        print('Fold',i,len(proto),len(pos[True]),len(neg),flush=True)
        for r in rows:
            if r['fold']!=i:
                continue
            k,c=r['key'],r['contact']
            if k in train+dev or c is not None and (k not in held or labels[k]!=c):
                raise ValueError('Held drift')
            x,ok=pw.features(cache[k],proto)
            t=bank[k][1]
            for n,w in weights.items():
                s=pw.scores(x,ok,w)
                r[n]=tr.alarms(s.tolist(),t,levels[n])
                r[n+'_union']=rec.merge(r['motion_only_guard'],r[n])
                if c is not None:
                    r[n+'_quality']=diagnostic(s,t,c)
        if i==0:
            for k,(record,t,c) in external():
                if k in bank:
                    raise ValueError('External overlap')
                x,ok=pw.features(record,proto)
                for n,w in weights.items():
                    s=pw.scores(x,ok,w)
                    alarms=tr.alarms(s.tolist(),t,levels[n])
                    proxy.append(dict(key=k,model=n,alarms=alarms,status=ext.player.classify(c-alarms[0] if alarms else None),
                                      quality=diagnostic(s,t,c)))
    results=rec.evaluate(rows,['V1','motion_only_guard',*MODES,*[n+'_union' for n in MODES]])
    quality={}
    for n in MODES:
        items=[r[n+'_quality'] for r in rows if r.get(n+'_quality')]
        quality[n]=dict(n=len(items),rank=float(np.mean([r['rank'] for r in items])),
                        higher=sum(r['gap']>0 for r in items))
    write_json(OUT/'events.json',rows)
    write_json(OUT/'results.json',dict(results=results,quality=quality,proxy=proxy))
    print(results,quality)
    print([(r['model'],r['key'],r['status']) for r in proxy])


if __name__=='__main__':
    run()
