"""Controlled addition of seven weakly labelled UBI recordings to Re-DID."""
import torch
from src import ubi_clock_trial as u
from src.foundation_io import sha256,write_json

OUT=u.OUT/'joint'
NAMES=('redid','original','corrected')
pt,tr,read=u.pt,u.tr,u.read


def reference(cache,bank,labels,train):
    positive={}
    for k in train:
        if labels[k] is None:
            continue
        t=bank[k][1]
        z,v=u.paths(cache[k])
        before,target=pt.pw.masks(t,labels[k])
        if (target&v).any() and (before&v).any():
            positive[k]=(z[target&v],z[before&v],None)
    return positive


def run():
    torch.set_num_threads(1)
    prior=read(u.OUT/'plan.json')
    if prior['script']!=sha256(u.__file__) or prior['source']!=sha256(u.cc.OUT/'hashes.json'):
        raise ValueError('Changed trial')
    write_json(OUT/'plan.json',dict(script=sha256(__file__),parent=sha256(u.OUT/'plan.json'),
        primary='corrected',baseline='redid',exploratory=True))
    samples,_=u.load()
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache=pt.u.features(bank)
    extra=pt.extras()
    rows=[{k:r[k] for k in ('key','fold','contact','assigned','V1','motion_only_guard')}
          for r in read(u.OUT/'events.json')]
    proxy=[]
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        prior=read(u.OUT/f'fold{i}.json')
        if (set(train)&set(dev+held) or set(dev)&set(held) or set(extra)-set(train)
            or set(samples)&set(bank) or prior['normal_train']!=[k for k in train if labels[k] is None]
            or prior['normal_dev']!=[k for k in dev if labels[k] is None]):
            raise ValueError('Unexpected groups')
        normal={k:[cache[k]]+extra.get(k,[]) for k in prior['normal_train']+prior['normal_dev']}
        rivals=[]
        for k in prior['normal_train']:
            q=torch.cat([x[v] for x,v in map(u.paths,normal[k])])
            if len(q):
                rivals.append(q)
        pos=reference(cache,bank,labels,train)
        base=list(pos.values())
        w=torch.stack([u.fit(base+suffix,rivals) for suffix in
            ([],[v[0] for v in samples.values()],[v[-1] for v in samples.values()])],1)
        def logits(d):
            x,v=u.paths(d)
            return torch.where(v[:,None],x@w,-torch.inf)
        levels=torch.stack([logits(d).amax(0) for parts in normal.values() for d in parts]).amax(0)
        if not torch.isfinite(levels).all():
            raise ValueError('Invalid levels')
        write_json(OUT/f'fold{i}.json',dict(positive=list(pos),additional=list(samples),names=NAMES,
            levels=levels.tolist(),weights=w.T.tolist()))
        def evaluate(data,t,c):
            scores=logits(data)
            for j,name in enumerate(NAMES):
                alarm=tr.alarms(scores[:,j].tolist(),t,float(levels[j]))
                yield name,alarm,pt.diagnostic(scores[:,j],t,c) if c is not None else None
        for r in rows:
            if r['fold']!=i:
                continue
            k,c=r['key'],r['contact']
            if k in train+dev or c is not None and (k not in held or labels[k]!=c):
                raise ValueError('Held group drift')
            for name,alarm,q in evaluate(cache[k],bank[k][1],c):
                r[name]=alarm
                r[name+'_quality']=q
                r[name+'_union']=u.rec.merge(r['motion_only_guard'],alarm)
        if i==0:
            for k,(data,t,c) in pt.external():
                for name,alarm,q in evaluate(data,t,c):
                    proxy.append(dict(key=k,name=name,alarms=alarm,quality=q,
                        first=pt.ext.player.classify(c-alarm[0] if alarm else None)))
        print(i,len(pos),flush=True)
    result=u.rec.evaluate(rows,[*NAMES,*[n+'_union' for n in NAMES]])
    write_json(OUT/'report.json',dict(results=result,external=proxy))
    write_json(OUT/'events.json',rows)
    print(result,[(x['key'],x['name'],x['first']) for x in proxy])


if __name__=='__main__':
    run()
