"""Three-seed agreement on a motion region. No annotation inputs."""
from itertools import combinations
import torch
from src import region_specificity as s
from src.foundation_io import write_json,sha256

w,g,read=s.w,s.w.g,s.w.read
OUT=s.OUT/'agreement'
MODES=('overlap','order','joint')


def load(i):
    parent=g.run.OUT
    path=parent/f'fold{i}.pt'
    if sha256(path)!=read(parent/'frozen.json')[path.name]:
        raise ValueError('Changed weights')
    state=torch.load(path,map_location='cpu',weights_only=True)
    nets=[]
    for params in state['models']:
        net=g.pm.network()
        net.load_state_dict(params)
        nets.append(net.eval())
    if len(nets)!=3:
        raise ValueError('Expected three seeds')
    return nets,state['level'],set(state['train']+state['dev'])


def agree(positions,scores):
    if len(positions)!=3 or scores.shape!=(3,3) or not torch.isfinite(scores).all():
        raise ValueError('Invalid score bank')
    shared=min(max(0,12-abs(x-u))*max(0,12-abs(y-v)) for (x,y),(u,v) in combinations(positions,2))
    overlap=shared>=72
    order=bool((scores[:,0]>scores[:,1:].amax(1)).all())
    return dict(shared=shared,overlap=overlap,order=order,joint=order and overlap)


def evidence(nets,x):
    q=torch.stack([x,x.reshape(3,3,18,32).flip(0).reshape_as(x),x[-3:].repeat(3,1,1)])
    pred=[g.pm.predict([net],q) for net in nets]
    positions=[loc[0].tolist() for _,loc in pred]
    scores=torch.stack([z for z,_ in pred])
    return dict(**agree(positions,scores),positions=positions,scores=scores.tolist())


def run():
    torch.set_num_threads(1)
    source=s.OUT/'results.json'
    write_json(OUT/'plan.json',dict(code=sha256(__file__),prior=sha256(source),
        weights=read(g.run.OUT/'frozen.json'),primary='overlap',secondary=['order','joint'],
        criterion='all pairs share at least half a crop',posthoc=True))
    rows=read(source)['rows']
    data=g.f.inputs()
    heads=[load(i) for i in range(5)]
    signals={(r['key'],r['fold'],r['t']):r for r in read(source)['items']}
    items=[]
    for r in rows:
        k,i=r['key'],r['fold']
        nets,level,excluded=heads[i]
        if k in excluded:
            raise ValueError('Overlap')
        votes={}
        for t in r['both']:
            if not signals[k,i,t]['spatial']:
                continue
            x,times=data[k][:2]
            sample=x[times.tolist().index(t)]
            if g.pm.predict(nets,sample[None])[0].item()<=level:
                raise ValueError('Trigger drift')
            votes[t]=evidence(nets,sample)
            items.append(dict(key=k,fold=i,t=t,**votes[t]))
        for name in MODES:
            r['ag_'+name]=g.trial.rec.merge(r['motion_only_guard'],[t for t,v in votes.items() if v[name]])
    table=g.trial.rec.evaluate(rows,['motion_only_guard','region_spatial',*['ag_'+name for name in MODES]])
    write_json(OUT/'results.json',dict(table=table,events=items,rows=rows))
    print(table)


if __name__=='__main__':
    run()
