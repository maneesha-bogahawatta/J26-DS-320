"""Additional offline comparator, fitted and selected on development material only."""
from src.xd_transfer_study import BASE, OUT, enrich, guard, raw, torch
from torch import nn


class Neighbor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(1,width,1))
        self.register_buffer('scale', torch.ones(1,width,1))
        self.register_buffer('bank', torch.empty(0))
        self.register_buffer('y', torch.empty(0))

    def representation(self, x):
        a = torch.asinh((x-self.mean)/self.scale)
        return torch.cat([a.mean(2),a.std(2),a[:,:,-1]-a[:,:,0]],1)

    def fit(self, data):
        xs, ys = [], []
        for key,x in data[2].items():
            y=data[3][key]
            xs.append(x[y>=0])
            ys.append(y[y>=0])
        x=torch.cat(xs)
        self.mean.copy_(x.mean((0,2),keepdim=True))
        self.scale.copy_(x.std((0,2),keepdim=True).clamp_min(.001))
        self.y=torch.cat(ys).float()
        self.bank=self.representation(x)
        return self

    def forward(self,x):
        distances=torch.cdist(self.representation(x),self.bank)
        near=distances.topk(self.k,largest=False).indices
        votes=self.y[near].sum(1)
        return ((votes+.5)/(self.k-votes+.5)).log()-torch.logit(self.y.mean())


def restore(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=Neighbor(state['state']['mean'].size(1))
    model.bank=state['state']['bank']
    model.y=state['state']['y']
    model.load_state_dict(state['state'])
    model.k=state['k']
    return [model.eval()], state['choice']['level']


def run():
    torch.set_num_threads(2)
    folder=OUT/'frozen'
    protocol=raw.read(folder/'protocol.json')
    plan=raw.read(BASE/'plan.json')
    guard(plan)
    if (OUT/'comparison.json').exists() or protocol['plan']!=raw.sha256(BASE/'plan.json'):
        raise ValueError('Evaluation closed or plan changed')
    fit,dev=[enrich(raw.load(plan['rows'],r)) for r in ('fit','dev')]
    model=Neighbor(next(iter(fit[2].values())).size(1)).fit(fit)
    trials=[]
    for k in (9,35,101):
        model.k=k
        choice,_=raw.select(dev,raw.predict([model],dev),max_alarms=1)
        trials.append(dict(k=k,**choice))
        print(trials[-1],flush=True)
    best=max(trials,key=lambda r:(r['timely'],r['stable'],-r['false_alarms'],-r['premature']))
    file=folder/'neighbor.pt'
    with file.open('xb') as f:
        torch.save(dict(k=best['k'],state=model.state_dict(),choice=best),f)
    raw.write_json(folder/'neighbor.json',dict(trials=trials,choice=best,sha=raw.sha256(file),
                                              protocol=raw.sha256(folder/'protocol.json')))


if __name__=='__main__':
    run()
