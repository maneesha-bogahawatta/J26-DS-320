"""Privileged training crop recovery. All held predictions use causal flow only."""
import io
from statistics import mean
import torch
from src import participant_trial as trial, backward_regions as back
from src.foundation_io import write_json,write_new,sha256,write_csv

f,m,pm=trial.f,trial.m,trial.pm
OUT=back.OUT/'models'
read=trial.read


def augment(groups,train,data,proposals):
    pos,neg,aux=groups
    additions=[]
    for k in train:
        if not proposals.get(k):
            continue
        x,t,c,_,idx=data[k]
        indices=[]
        targets=[]
        weights=[]
        for tick,items in sorted(proposals[k].items()):
            j=int(tick)
            if (c is None or not 1<=c-float(t[j])<=3 or any(
                    q['frame']!=int(idx[j]) or q['seed']<=q['frame'] or q['support']<5 for q in items)):
                raise ValueError('Provisional clock mismatch')
            indices.append(j)
            targets.append(f.target([q['rect'] for q in items]))
            weights.append(.25*len(items))
        additions.append((x[indices],torch.stack(targets),torch.tensor(weights)))
    # Match the total normalization of the original auxiliary loss.
    # Each provisional box adds half the weight of a publisher box.
    scale=(len(aux)+len(additions))/len(aux)
    return pos,neg,[(x,y,w*scale) for x,y,w in aux+additions]


def run():
    torch.set_num_threads(1)
    base=back.OUT/'provisional.json'
    if read(back.OUT/'plan.json')['script']!=sha256(back.__file__):
        raise ValueError('Provenance')
    proposals=read(base)
    plan,_,_,labels=m.prior.fit.prepare()
    write_json(OUT/'protocol.json',dict(code=sha256(__file__),provisional=sha256(base),fit=sha256(f.__file__),
        guard=sha256(pm.__file__),seeds=m.SEEDS,weight=.5,calibration='development normal max',
        endpoint='timely first alarm, held publisher region coverage',manual=False))
    data=f.inputs()
    receipts={}
    for i in range(5):
        train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
        if set(train)&set(dev+held) or set(dev)&set(held) or any(data[k][2]!=labels[k] for k in train+dev):
            raise ValueError('Invalid partition')
        groups=augment(f.prepare(data,train),train,data,proposals)
        normal=torch.cat([data[k][0] for k in dev if labels[k] is None])
        nets=[f.fit(groups,'participant',seed) for seed in m.SEEDS]
        level=float(pm.predict(nets,normal)[0].max())
        path=OUT/f'fold{i}.pt'
        buf=io.BytesIO()
        used=sorted(k for k in train if proposals.get(k))
        torch.save(dict(level=level,train=train,dev=dev,used=used,models=[net.state_dict() for net in nets]),buf)
        write_new(path,buf.getvalue())
        receipts[path.name]=sha256(path)
        print(i,level,len(used),flush=True)
    write_json(OUT/'frozen.json',receipts)
    evaluate(data,plan)


def evaluate(data,plan):
    hashes=read(OUT/'frozen.json')
    rows=read(f.OUT/'events.json')
    points=read(f.OUT/'locations.json')
    for i in range(5):
        train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
        path=OUT/f'fold{i}.pt'
        if sha256(path)!=hashes[path.name]:
            raise ValueError('Checkpoint')
        state=torch.load(path,weights_only=True,map_location='cpu')
        if state['train']!=train or state['dev']!=dev or set(state['used'])-set(train):
            raise ValueError('Split drift')
        nets=[]
        for weights in state['models']:
            net=pm.network()
            net.load_state_dict(weights)
            nets.append(net.eval())
        for r in rows:
            if r['fold']!=i:
                continue
            trial.check(r,train,dev,held,data)
            k=r['key']
            x,t,c,_,_=data[k]
            z,loc=pm.predict(nets,x)
            r['backward']=m.prior.alarms(z.tolist(),t.tolist(),state['level'])
            r['backward_combined']=trial.rec.merge(r['contrast'],r['backward'])
            if c is not None:
                points[k]['backward']=loc.tolist()
                r['backward_rank']=trial.gap.rank(z,t,c)
    table=trial.rec.evaluate(rows,['motion_only_guard','participant','backward','participant_combined','backward_combined'])
    write_json(OUT/'events.json',rows)
    write_json(OUT/'points.json',points)
    coverage=[]
    for k,ann in f.annotations(list(points),data).items():
        for j,boxes in ann.items():
            coverage.append(dict(key=k,tick=j,people=len(boxes),**{mode:int(all(f.ref.covers(points[k][mode][j],b)
                for b in boxes)) for mode in ('participant','backward')}))
    write_csv(OUT/'coverage.csv',coverage)
    ranks={mode:mean(r[mode+'_rank'] for r in rows if r.get(mode+'_rank') is not None)
           for mode in ('participant','backward')}
    write_json(OUT/'report.json',dict(events=table,ranking=ranks))
    print(table,ranks,flush=True)


if __name__=='__main__':
    run()
