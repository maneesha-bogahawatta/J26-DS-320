"""Video-only inference after learning from paired UCA captions and UCF clips."""
from statistics import mean
import torch
from torch.nn import functional as F
import numpy as np
from src import uca_transport as ot, uca_backgrounds as bg, motion_recurrence as rec
from src.foundation_io import sha256,write_json,write_csv

v=bg.v
tr=ot.tr
read=tr.read
OUT=v.fetch.OUT/'trial'


def matches(x,bank,owners):
    # Three distinct adjacent samples with the same nearest source.
    sim,ix=(F.normalize(x.double())@bank.T).max(1)
    who=owners[ix]
    if len(x)<3:
        return []
    ok=(sim>.98).unfold(0,3,1).all(1)
    ok&=(who[2:]==who[:-2])&(who[1:-1]==who[:-2])
    return sorted(set(who[:-2][ok].tolist()))


def features(bank):
    expected=read(tr.pc.fc.ROOT/'hashes.json')
    cache={}
    for k,(x,t) in bank.items():
        path=tr.pc.fc.ROOT/(k+'.npz')
        if sha256(path)!=expected[k]:
            raise ValueError('Clock file drift')
        with np.load(path) as z:
            cache[k]=tr.features(x,z['segment'].tolist(),t)
    return cache


def build(bank):
    index=read(v.OUT/'index.json')
    if index['code']!=sha256(v.__file__) or index['manifest']!=sha256(v.fetch.OUT/'manifest.json'):
        raise ValueError('Video index changed')
    labels=read(v.cb.SOURCE)
    captions=[dict(key=k,text=labels[k]['sentences'][r['caption_index']]) for k,r in index['rows'].items() if 'hash' in r]
    vectors={r['key']:x for r,x in zip(captions,v.cb.encode(captions),strict=True)}
    files=[(v.OUT,k,r['hash']) for k,r in index['rows'].items() if 'hash' in r]
    files.extend((bg.OUT,k,h) for k,h in read(bg.OUT/'hashes.json').items())
    keys=sorted(bank)
    entries=[bank[k][0] for k in keys]
    seen={r['digest'] for r in tr.pc.fc.sources().values()}
    pos,negative,audit={},{},[]
    embedded=F.normalize(torch.cat(entries).double())
    owners=torch.repeat_interleave(torch.arange(len(keys)),torch.tensor(list(map(len,entries))))
    for root,k,h in files:
        path=root/(k+'.npz')
        if sha256(path)!=h or k in keys:
            raise ValueError('Feature identity')
        with np.load(path) as z:
            digest=str(z['digest'])
            x=torch.from_numpy(z['x']).double()
            scene=z['segment'].tolist()
            positive=root==v.OUT
            item=index['rows'].get(k,{})
            t=(z['ids']/(item['fps'] if positive else float(z['fps']))).tolist()
        neighbours=matches(x,embedded,owners)
        reason='duplicate' if digest in seen or neighbours else 'included'
        if reason=='included':
            example=ot.example(x,t,scene,item.get('boundary'),vectors.get(k))
            if example is None:
                reason='no_eligible_history'
            else:
                (pos if positive else negative)[k]=example
                seen.add(digest)
                embedded=torch.cat((embedded,F.normalize(x)))
                owners=torch.cat((owners,torch.full((len(x),),len(keys))))
                keys.append(k)
        audit.append(dict(source=k,positive=positive,reason=reason,similar_to=' '.join(keys[j] for j in neighbours)))
    write_csv(OUT/'screen.csv',audit)
    print('Training',len(pos),len(negative),'exclusions',[r['source'] for r in audit if r['reason']!='included'],flush=True)
    return pos,negative


def held_category(pos,negative):
    # Only the held video frames are scored. The caption timing is joined afterwards.
    metadata=read(v.OUT/'index.json')['rows']
    rows=[]
    for category in ('Fighting','Assault','Abuse'):
        training=[x for k,x in pos.items() if not k.startswith(category)]
        held=[k for k in pos if k.startswith(category)]
        for mode in ot.MODES:
            w,_=ot.train(training,list(negative.values()),mode)
            for k in held:
                r=metadata[k]
                with np.load(v.OUT/(k+'.npz')) as z:
                    t=z['ids']/r['fps']
                    pred=ot.infer(torch.from_numpy(z['x']),t,z['segment'].tolist(),w)
                lead=r['boundary']-torch.tensor(t,dtype=torch.double)
                p=pred[(lead>=1)&(lead<=3)&torch.isfinite(pred)]
                q=pred[(lead>3)&torch.isfinite(pred)]
                rank=None
                if len(p) and len(q):
                    d=p[:,None]-q[None,:]
                    rank=float(((d>0).double()+.5*(d==0)).mean())
                rows.append(dict(category=category,key=k,mode=mode,fitted=len(training),
                                 target=len(p),earlier=len(q),rank=rank))
    write_csv(OUT/'category.csv',rows)
    summary={}
    for name in ot.MODES:
        scores=[r['rank'] for r in rows if r['mode']==name and r['rank'] is not None]
        summary[name]=dict(n=len(scores),rank=mean(scores) if scores else None)
    write_json(OUT/'category.json',summary)
    print('Held category',summary,flush=True)


def main():
    torch.set_num_threads(1)
    plan,_,bank,labels=tr.fit.prepare()
    bank.update(tr.fit.d.backgrounds())
    cache=features(bank)
    rows=read(rec.OUT/'events.json')
    write_json(OUT/'protocol.json',dict(script=sha256(__file__),code=sha256(ot.__file__),
        videos=sha256(v.OUT/'index.json'),normal=sha256(bg.OUT/'hashes.json'),
        endpoint='first warning 1 to 3 seconds',primary='grounded',exploratory=True,
        calibration='max two consecutive train and development normal scores',reference=sha256(rec.OUT/'events.json')))
    pos,negative=build(bank)
    held_category(pos,negative)
    models={}
    for name in ot.MODES:
        w,mass=ot.train(list(pos.values()),list(negative.values()),name)
        models[name]=w
        write_json(OUT/(name+'.json'),dict(positive=list(pos),negative=list(negative),weights=w.tolist(),mass=mass.tolist()))
    levels=[]
    earlier={name:[] for name in ot.MODES}
    reference={r['key']:r for r in read(tr.cohort.u.ROOT/'results.json')}
    for i in range(5):
        train,dev,held=tr.fit.d.dt.partitions(plan,i)
        normal=[cache[k] for k in train+dev if labels[k] is None]
        for k,h in read(tr.n.ns.OUT/'receipt.json').items():
            path=tr.n.ns.OUT/(k+'.npz')
            if sha256(path)!=h or k not in train or labels[k] is not None:
                raise ValueError('Calibration drift')
            with np.load(path) as z:
                normal.extend(tr.features(torch.from_numpy(x),[0]*len(x),np.arange(len(x))*.4) for x in z.values())
        thresholds={name:max(float(tr.scores(part,w).max()) for part in normal) for name,w in models.items()}
        if not np.isfinite(list(thresholds.values())).all():
            raise ValueError('Bad threshold')
        levels.append(thresholds)
        for row in rows:
            if row['fold']!=i:
                continue
            k,c=row['key'],row['contact']
            t=bank[k][1]
            old=reference[k]
            if k in train+dev or (c is not None and (k not in held or c!=labels[k] or max(t)>=c)):
                raise ValueError('Held population drift')
            if c!=old['contact']:
                raise ValueError('Reference label changed')
            row['V1']=old['V1']
            for name,w in models.items():
                z=tr.scores(cache[k],w)
                row[name]=tr.alarms(z.tolist(),t,thresholds[name])
                if c is not None:
                    lead=c-torch.tensor(t,dtype=torch.double)
                    p=z[(lead>=1)&(lead<=3)&torch.isfinite(z)]
                    q=z[(lead>3)&torch.isfinite(z)]
                    if len(p) and len(q):
                        diff=p[:,None]-q[None,:]
                        earlier[name].append(float(((diff>0).double()+.5*(diff==0)).mean()))
            row['combined']=rec.merge(row['motion_only_guard'],row['grounded'])
    results=rec.evaluate(rows,['V1','motion_only_guard',*ot.MODES,'combined'])
    ranks={n:dict(sources=len(a),mean=mean(a)) for n,a in earlier.items()}
    write_json(OUT/'events.json',rows)
    write_json(OUT/'report.json',dict(results=results,ranks=ranks,thresholds=levels))
    print(results,ranks)


if __name__=='__main__':
    main()
