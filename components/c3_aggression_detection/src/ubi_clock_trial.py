"""Paired timing intervention with ordered change templates, CPU only."""
import itertools
import numpy as np
import torch
from torch.nn import functional as F
from src import ubi_clock_cache as cc, peer_trial as pt
from src.foundation_io import write_json,sha256

tr,read,rec=pt.tr,pt.read,pt.rec
OUT=cc.OUT/'trial'


def paths(data):
    z,valid,reset=data
    # Two subintervals and their displacement. Never join segments or gaps.
    ok=valid & valid.roll(1) & ~reset
    ok[0]=False
    prev=z.roll(1,0)
    return F.normalize(torch.cat([prev,z,z-prev],1)),ok


def sample(x,t,segment,onset):
    mask=t<onset
    if not mask.any():
        raise ValueError('Empty prefix')
    t=t[mask]
    data=tr.features(x[mask],segment[mask].tolist(),t)
    z,ok=paths(data)
    before,target=pt.pw.masks(t,onset)
    linked=before & ok
    hit=target & ok
    if not hit.any() or not linked.any():
        raise ValueError('No comparable history')
    return z[hit],z[linked],t[hit.numpy()].tolist()


def fit(samples,normal):
    # Equal source weights. Compare each prototype to its closest pre-window
    # motion and to lookalikes from three different normal sources.
    p=torch.stack([F.normalize(x.mean(0),dim=0) for x,_,_ in samples])
    past=torch.stack([q[(q@v).argmax()] for v,(_,q,_) in zip(p,samples,strict=True)])
    if len(normal)<3:
        raise ValueError('Controls')
    near=torch.stack([q[(p@q.T).argmax(1)] for q in normal],1)
    idx=(p[:,None]*near).sum(2).topk(3,dim=1).indices
    hard=near[torch.arange(len(p))[:,None],idx].mean(1)
    delta=p-.5*(past+hard)
    w=delta.T@torch.linalg.solve(delta@delta.T+torch.eye(len(p),dtype=p.dtype),p.new_ones(len(p)))
    if not torch.isfinite(w).all() or w.norm()<1e-9:
        raise ValueError('Invalid weights')
    return w


def score(data,w):
    z,ok=paths(data)
    return torch.where(ok,z@w,-torch.inf)


def load():
    rows=cc.roster()
    plan=read(cc.OUT/'plan.json')
    if rows!=plan['rows'] or sha256(cc.__file__)!=plan['code']:
        raise ValueError('Roster drift')
    hashes=read(cc.OUT/'hashes.json')
    items={}
    for r in rows:
        k=r['key']
        file=cc.OUT/(k+'.npz')
        if sha256(file)!=hashes[k]:
            raise ValueError('Cache drift')
        with np.load(file) as z:
            if str(z['digest'])!=r['digest']:
                raise ValueError('Digest mismatch')
            raw=torch.from_numpy(z['x'])
            t=z['ids']/r['fps']
            choices=[r['original']]
            if r['verdict']!='keep':
                choices.append(r['corrected'])
            items[k]=[sample(raw,t,z['segment'],onset) for onset in choices]
    return items,rows


def run():
    torch.set_num_threads(1)
    samples,roster=load()
    changed=[k for k,v in samples.items() if len(v)==2]
    if len(changed)!=3:
        raise ValueError('Expected three timing changes')
    reference=pt.OUT/'events.json'
    write_json(OUT/'plan.json',dict(script=sha256(__file__),reference=sha256(reference),
        source=sha256(cc.OUT/'hashes.json'),changed=changed,primary='111',baseline='000',
        factor='1 replaces the corresponding original with VA30 onset',calibration='max normal train and dev',
        ticks={k:[x[2] for x in v] for k,v in samples.items()},external_fold=0,experimental=True))
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache=pt.u.features(bank)
    extra=pt.extras()
    rows=[{k:r[k] for k in ('key','fold','assigned','contact','V1','motion_only_guard')} for r in read(reference)]
    groups={r['group'] for r in roster}
    known={r['video_id']:r for r in cc.load_locked(cc.LOCK) if r['split']!='test'}
    if (set(samples)&set(bank) or groups & {known[k]['leakage_group'] for k in bank if k in known}
        or {r['digest'] for r in roster}&{r['digest'] for r in tr.pc.fc.sources().values()}):
        raise ValueError('Group overlap')
    modes=[''.join(b) for b in itertools.product('01',repeat=3)]
    external=dict(pt.external())
    proxy=[]
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        if (set(extra)-set(train) or set(train)&set(dev+held) or set(dev)&set(held)
            or any(labels[k] is not None for k in extra)):
            raise ValueError('Split drift')
        normal={k:[cache[k]]+extra.get(k,[]) for k in train+dev if labels[k] is None}
        rivals=[]
        for k in train:
            if k in normal:
                q=torch.cat([x[v] for x,v in map(paths,normal[k])])
                if len(q):
                    rivals.append(q)
        weights={}
        for name in modes:
            pick=dict(zip(changed,map(int,name)))
            weights[name]=fit([v[pick.get(k,0)] for k,v in samples.items()],rivals)
        w=torch.stack(list(weights.values()),1)
        def logits(d):
            z,ok=paths(d)
            return torch.where(ok[:,None],z@w,-torch.inf)
        levels=torch.stack([logits(d).amax(0) for parts in normal.values() for d in parts]).amax(0)
        if not torch.isfinite(levels).all():
            raise ValueError('Invalid cutoff')
        write_json(OUT/f'fold{i}.json',dict(modes=modes,weights=w.T.tolist(),levels=levels.tolist(),
            normal_train=[k for k in normal if k in train],normal_dev=[k for k in normal if k in dev]))
        for r in rows:
            if r['fold']!=i:
                continue
            k,c=r['key'],r['contact']
            t=bank[k][1]
            if k in train+dev or c is not None and (k not in held or max(t)>=c or labels[k]!=c):
                raise ValueError('Evaluation leakage')
            scores=logits(cache[k])
            for j,n in enumerate(modes):
                r[n]=tr.alarms(scores[:,j].tolist(),t,float(levels[j]))
                if c is not None:
                    r[n+'_quality']=pt.diagnostic(scores[:,j],t,c)
                if n in ('000','111'):
                    r[n+'_union']=rec.merge(r['motion_only_guard'],r[n])
        if i==0:
            for k,(record,t,c) in external.items():
                z=logits(record)
                for j,n in enumerate(modes):
                    warnings=tr.alarms(z[:,j].tolist(),t,float(levels[j]))
                    proxy.append(dict(key=k,mode=n,warnings=warnings,quality=pt.diagnostic(z[:,j],t,c),
                        status=pt.ext.player.classify(c-warnings[0] if warnings else None)))
        print('Fold',i,len(rivals),flush=True)
    result=rec.evaluate(rows,['V1','motion_only_guard',*modes,'000_union','111_union'])
    for r in result:
        n=r['model']
        if n in modes:
            q=[z[n+'_quality'] for z in rows if z.get(n+'_quality')]
            r.update(comparable=len(q),rank=float(np.mean([v['rank'] for v in q])),
                     ordered=sum(v['gap']>0 for v in q))
        print(n,r['timely'],r['premature'],round(r['mean'],3),r.get('rank'),r.get('ordered'))
    write_json(OUT/'events.json',rows)
    write_json(OUT/'report.json',dict(results=result,external=proxy))


if __name__=='__main__':
    run()
