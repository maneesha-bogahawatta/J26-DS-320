"""Regularized motion whitening with a fold-local participant prior and a delivery target."""
import torch
from torch.nn import functional as F
from src import delivery_train as d
from src.foundation_io import sha256,write_json,write_csv

ROOT=d.OUT/'contrast'


def change(x):
    x=F.normalize(x.double())
    i=torch.arange(len(x))
    sums=torch.cat((x.new_zeros(1,x.shape[1]),x.cumsum(0)))
    past=(sums[i]-sums[(i-12).clamp_min(0)])/i.clamp(1,12)[:,None]
    diff=x-past
    diff[0]=0
    return diff/diff.norm(dim=1,keepdim=True).clamp_min(.10)


def fit_direction(keys,cache,prior):
    # One second moment per normal source. Ridge = average eigenvalue.
    background=[]
    timing=[]
    for k in keys:
        c,_,x,label=cache[k]
        dx=change(x)
        if label['contact_s'] is None:
            background.append(dx.T@dx/len(dx))
            continue
        times=x.new_tensor([r['t_s'] for r in c['records']])
        pre,target=d.masks(times,label['contact_s'],d.MODES['delayed'])
        if not pre.all(0).any() or not target.any(1).all():
            raise ValueError(k)
        timing.append(torch.stack([dx[m].mean(0) for m in target]).mean(0)-dx[pre.all(0)].mean(0))
    moment=torch.stack(background).mean(0)
    direction=F.normalize(torch.stack(timing).mean(0),dim=0)
    base=F.normalize(prior+direction,dim=0)
    ridge=moment.diagonal().mean().clamp_min(1e-8)
    white=F.normalize(torch.linalg.solve(moment+ridge*torch.eye(len(prior)),base),dim=0)
    return torch.stack((prior,base,white),dim=1)


def run():
    torch.set_num_threads(1)
    _,plan,_,cache,_,_=d.dt.prepare()
    modes=('prior','timed','white')
    records=d.read(d.OUT/'crossing/results.json')
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),base=sha256(d.__file__),modes=modes,
               primary='white',delay=.2,level='strict dev negative maximum',exploratory=True))
    backgrounds=d.backgrounds()
    result=[]
    for fold in range(5):
        train,dev,test=d.dt.partitions(plan,fold)
        state=torch.load(d.OUT/'crossing'/f'fold{fold}.pt',weights_only=True)
        if state['train']!=train or state['dev']!=dev:
            raise ValueError('Split mismatch')
        axes=fit_direction(train,cache,state['directions'][0])
        level=torch.stack([(change(cache[k][2])@axes).amax(0) for k in dev
                            if cache[k][3]['contact_s'] is None]).amax(0)
        path=ROOT/f'fold{fold}.pt'
        if not path.exists():
            torch.save(dict(train=train,dev=dev,level=level,axes=axes),path)
        frozen=torch.load(path,weights_only=True)
        if not torch.equal(axes,frozen['axes']) or not torch.equal(level,frozen['level']):
            raise ValueError('Changed model')
        for r in records:
            if r['fold']!=fold:
                continue
            k=r['key']
            if k in train+dev or (k not in test and k not in backgrounds):
                raise ValueError('Overlap')
            x=cache[k][2] if k in test else backgrounds[k][0]
            scores=change(x)@axes
            row={key:r[key] for key in ('key','cohort','contact','seconds','fold')}
            for j,name in enumerate(modes):
                row[name]=d.alarms(r['times'],scores[:,j].tolist(),level[j].item())
            result.append(row)
    if len({r['key'] for r in result})!=113:
        raise ValueError('Wrong roster')
    report=[]
    for m in modes:
        pos=[r for r in result if r['contact'] is not None]
        neg=[r for r in result if r['cohort'] in ('main','extra','fresh')]
        lead=[r['contact']-r[m][0] for r in pos if r[m]]
        count=sum(len(r[m]) for r in neg)
        report.append(dict(name=m,nominal=sum(1<=v<=3 for v in lead),hits200=sum(1.2<=v<=3.2 for v in lead),
            early200=sum(v>3.2 for v in lead),silent=len(pos)-len(lead),alarms=count,
            rate=count*3600/sum(r['seconds'] for r in neg),additional=sum(len(r[m]) for r in result if r['cohort']=='actor_only')))
    write_json(ROOT/'records.json',result)
    write_csv(ROOT/'summary.csv',report)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
