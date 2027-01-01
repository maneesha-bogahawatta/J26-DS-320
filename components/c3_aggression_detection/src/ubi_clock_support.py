"""Post hoc conditional support from a separate UBI-trained head."""
import torch
from src import ubi_clock_trial as u, ubi_clock_joint as joint
from src.foundation_io import write_json,sha256

OUT=joint.OUT/'support'
MODES=('publisher','reviewed')


def calibration(pairs):
    # Give each normal recording the same mass even with extra sections.
    if len(pairs)<3 or any(x.ndim!=2 or x.size(1)!=3 or not len(x) or not torch.isfinite(x).all() for x in pairs):
        raise ValueError('Calibration inputs')
    mean=torch.stack([x.mean(0) for x in pairs]).mean(0)
    cov=torch.stack([(x-mean).T@(x-mean)/len(x) for x in pairs]).mean(0)
    slope=cov[0,1:]/cov[0,0].clamp_min(1e-9)
    residual=torch.cat([x[:,1:]-x[:,:1]*slope for x in pairs])
    weight=torch.cat([x.new_full((len(x),),1/len(x)) for x in pairs])
    high=[]
    for r in residual.T:
        s,j=r.sort()
        high.append(s[torch.where(weight[j].cumsum(0)>=.95*len(pairs))[0][0]])
    return slope,torch.stack(high)


def run():
    torch.set_num_threads(1)
    rows=u.read(joint.OUT/'events.json')
    plan,_,bank,labels=u.tr.fit.prepare()
    bank.update(u.tr.fit.d.backgrounds())
    cache=u.pt.u.features(bank)
    extra=u.pt.extras()
    levels=[]
    external=[]
    write_json(OUT/'plan.json',dict(script=sha256(__file__),source=sha256(joint.OUT/'events.json'),
        posthoc=True,primary='reviewed',threshold='95th percentile normal support after linear residualization'))
    for i in range(5):
        train,dev,held=u.tr.fit.d.dt.partitions(plan,i)
        base=u.read(joint.OUT/f'fold{i}.json')
        aux=u.read(u.OUT/f'fold{i}.json')
        if set(base['positive'])-set(train) or set(extra)-set(train) or set(base['additional'])&set(bank):
            raise ValueError('Group drift')
        threshold=base['levels'][base['names'].index('redid')]
        w=torch.tensor([base['weights'][base['names'].index('redid')]]+
                       [aux['weights'][aux['modes'].index(n)] for n in ('000','111')],dtype=torch.double).T
        def raw(d):
            z,valid=u.paths(d)
            return z@w,valid
        pairs=[]
        for k in train:
            if labels[k] is None:
                p=torch.cat([x[v] for x,v in map(raw,[cache[k]]+extra.get(k,[]))])
                if len(p):
                    pairs.append(p)
        slope,level=calibration(pairs)
        levels.append(dict(fold=i,slope=slope.tolist(),level=level.tolist()))
        def decisions(data,t):
            x,v=raw(data)
            margin=x[:,1:]-x[:,:1]*slope
            for j,n in enumerate(MODES):
                ok=v & (x[:,0]>threshold) & (margin[:,j]>level[j])
                yield n,u.tr.alarms(ok.tolist(),t,0)
        for r in rows:
            if r['fold']!=i:
                continue
            k=r['key']
            if k in train+dev or r['contact'] is not None and k not in held:
                raise ValueError('Held drift')
            for name,ticks in decisions(cache[k],bank[k][1]):
                r[name]=ticks
                r[name+'_union']=u.rec.merge(r['motion_only_guard'],ticks)
        if i==0:
            for k,(data,t,c) in u.pt.external():
                for name,ticks in decisions(data,t):
                    external.append(dict(key=k,name=name,ticks=ticks,first=u.pt.ext.player.classify(c-ticks[0] if ticks else None)))
    result=u.rec.evaluate(rows,[*MODES,*[n+'_union' for n in MODES]])
    write_json(OUT/'events.json',rows)
    write_json(OUT/'results.json',dict(results=result,external=external,levels=levels))
    print(result,external)


if __name__=='__main__':
    run()
