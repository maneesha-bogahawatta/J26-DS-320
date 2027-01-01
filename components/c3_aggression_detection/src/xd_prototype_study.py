"""Offline metric-learning experiment using the existing frozen study partitions."""
import argparse
import math
from torch.nn import functional as F
from src.xd_style_study import BASE, OUT, SEEDS, BOOST, raw, guard, load_test, verify, torch, nn, Path
from src.xd_style_recount import STYLE
from src.raw_forest_trial import paired_rank


class PrototypeNet(nn.Module):
    def __init__(self,width,k):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,width,1))
        self.register_buffer('scale',torch.ones(1,width,1))
        self.embed=nn.Sequential(nn.Linear(width*6,64),nn.LayerNorm(64),
                                 nn.GELU(),nn.Dropout(.25),nn.Linear(64,24))
        self.centres=nn.Parameter(torch.randn(2,k,24))

    def forward(self,x):
        z=torch.asinh((x-self.mean)/self.scale).flatten(1)
        u=F.normalize(self.embed(z),dim=-1)
        similarity=torch.einsum('bd,ckd->bck',u,F.normalize(self.centres,dim=-1))
        logits=torch.logsumexp(8*similarity,dim=-1)
        return logits[:,1]-logits[:,0]


def transform(data):
    values={}
    for name,x in data[2].items():
        v=torch.log1p(x*100)
        base=v.mean(2)
        hist=torch.cat([base[:1].expand(12,-1),base],0).unfold(0,12,1)[:-1]
        residual=(v-hist.mean(2,keepdim=True))/(.2+hist.std(2,keepdim=True))
        values[name]=torch.cat((residual,v-v.mean(1,keepdim=True)),1)
    return data[0],data[1],values,data[3]


def train(out):
    plan=raw.read(BASE/'plan.json')
    guard(plan)
    out.mkdir(parents=True,exist_ok=False)
    train_data,dev=[transform(raw.load(plan['rows'],role)) for role in ('fit','dev')]
    trials=[]
    candidates={}
    for k in (1,4,12):
        models=[raw.fit(train_data,s,factory=lambda width:PrototypeNet(width,k))[0] for s in SEEDS]
        candidates[k]=models
        scores=raw.predict(models,dev)
        choice,_=raw.select(dev,scores,max_alarms=1)
        row=dict(k=k,rank=paired_rank(dev,scores),**choice)
        trials.append(row)
        print('Development',row,flush=True)
    best=max(trials,key=lambda r:(r['timely'],r['stable'],-r['false_alarms'],-r['premature'],r['rank']['mean']))
    with (out/'prototype.pt').open('xb') as f:
        torch.save([m.state_dict() for m in candidates[best['k']]],f)
    raw.write_json(out/'freeze.json',dict(trials=trials,selected=best,seeds=SEEDS,
        counts=[len(train_data[0]),len(dev[0])],model=raw.sha256(out/'prototype.pt'),
        plan=raw.sha256(BASE/'plan.json'),roster=raw.sha256(OUT/'external.json'),
        weak_labels=True,xd_used_for_selection=False))


def evaluate(out):
    meta=raw.read(out/'freeze.json')
    for key,path in [('plan',BASE/'plan.json'),('roster',OUT/'external.json'),('model',out/'prototype.pt')]:
        if raw.sha256(path)!=meta[key]:
            raise ValueError('Study changed')
    nets=[]
    for state in torch.load(out/'prototype.pt',map_location='cpu',weights_only=True):
        net=PrototypeNet(state['mean'].shape[1],meta['selected']['k'])
        net.load_state_dict(state)
        nets.append(net.eval())
    data,roster=load_test()
    data=transform(data)
    scores=raw.predict(nets,data)
    stats,rows=raw.evaluate(data,scores,meta['selected']['level'])
    for r in rows:
        r['proxy_time_s']=r.pop('contact_s')
    check=verify(rows,roster)
    for k in ('timely','events','false_alarms','control_seconds','per_hour'):
        if not math.isclose(stats[k],check[k]):
            raise ValueError('Count mismatch')
    refs={'LightGBM':verify(raw.read(BOOST)['records'],roster),
          'MixStyle':verify(raw.read(STYLE/'results.json')['models']['mixstyle']['records'],roster)}
    raw.write_json(out/'comparison.json',dict(summary=stats,check=check,records=rows,
        archived=refs,verified_contact=False,previously_examined=True))
    print(stats,check,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('outputs/xd_prototype_20261217'))
    folder=parser.parse_args().out
    torch.set_num_threads(2)
    train(folder)
    evaluate(folder)
