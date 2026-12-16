"""Offline cross-dataset research benchmark. No XD fitting or tuning."""
import argparse
from pathlib import Path
import torch
from torch import nn
from src.cpu_reservoir_study import Reservoir, raw, guard
from src.xd_external_inputs import OUT

BASE = raw.ROOT
SEEDS = (103,211,307)


class Subspace(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,width,1))
        self.register_buffer('scale',torch.ones(1,width,1))
        self.register_buffer('subset',torch.randperm(width)[:(3*width)//4])
        self.net = nn.Sequential(nn.Linear(len(self.subset)*6,48),nn.LayerNorm(48),
                                 nn.GELU(),nn.Dropout(.4),nn.Linear(48,16),
                                 nn.SiLU(),nn.Linear(16,1))

    def forward(self,x):
        z = torch.asinh((x-self.mean)/self.scale)
        return self.net(z[:,self.subset].flatten(1)).flatten()


def enrich(data):
    x = {}
    for key, arr in data[2].items():
        z = torch.log1p(arr * 100)
        avg = z.mean(2)
        history = torch.cat([avg[:1].expand(8,-1),avg],0)
        prior = history.unfold(0,8,1)[:-1].median(2).values
        x[key] = torch.cat([arr,z-prior.unsqueeze(2)],1)
    return data[0],data[1],x,data[3]


def train():
    plan = raw.read(BASE/'plan.json')
    guard(plan)
    folder = OUT/'frozen'
    folder.mkdir(parents=True,exist_ok=False)
    fit, dev = [enrich(raw.load(plan['rows'],role)) for role in ('fit','dev')]
    models = [raw.fit(fit,s,factory=Subspace)[0] for s in SEEDS]
    best,_ = raw.select(dev,raw.predict(models,dev),max_alarms=1)
    with (folder/'new.pt').open('xb') as f:
        torch.save(dict(states=[m.state_dict() for m in models],level=best['level']),f)
    raw.write_json(folder/'protocol.json',dict(
        plan=raw.sha256(BASE/'plan.json'),development=best,fit=len(fit[0]),dev=len(dev[0]),
        seeds=SEEDS,new=raw.sha256(folder/'new.pt'),
        reservoir=raw.sha256(BASE/'reservoir_v1/research.pt'),test_selection=False,
        roster=raw.sha256(OUT/'external.json'),weak_labels=True))
    print(best)


def load_models(path, cls):
    state=torch.load(path,map_location='cpu',weights_only=True)
    nets=[]
    for weights in state['states']:
        net=cls(weights['mean'].shape[1])
        net.load_state_dict(weights)
        nets.append(net.eval())
    return nets,state['level']


def evaluate():
    from src.xd_neighbor_control import restore
    folder=OUT/'frozen'
    meta=raw.read(folder/'neighbor.json')
    if (meta['sha']!=raw.sha256(folder/'neighbor.pt') or
            meta['protocol']!=raw.sha256(folder/'protocol.json')):
        raise ValueError('Changed neighbor record')
    protocol=raw.read(folder/'protocol.json')
    files={'new':folder/'new.pt','reservoir':BASE/'reservoir_v1/research.pt',
           'roster':OUT/'external.json','plan':BASE/'plan.json'}
    if any(raw.sha256(path)!=protocol[k] for k,path in files.items()):
        raise ValueError('Changed protocol')
    rows=raw.read(files['roster'])
    if len(rows)!=len(set(r['group'] for r in rows)) or len(rows)!=139:
        raise ValueError('Unmatched source roster')
    try:
        raw.ROOT=OUT
        data=raw.load(rows,'eval')
        for label in data[1].values():
            label['kind']='xd_segment_proxy'
    finally:
        raw.ROOT=BASE
    results={}
    enhanced=enrich(data)
    for name,cls,d in [('reservoir',Reservoir,data),('new',Subspace,enhanced),('neighbor',None,enhanced)]:
        nets,level=load_models(files[name],cls) if cls else restore(folder/'neighbor.pt')
        stats,records=raw.evaluate(d,raw.predict(nets,d),level)
        for r in records:
            r['proxy_time_s']=r.pop('contact_s')
        if stats['events']!=22 or stats['controls']!=117:
            raise ValueError('Missing examples')
        results[name]=dict(summary=stats,records=records)
        print(name,stats,flush=True)
    if (OUT/'comparison.json').exists():
        raise FileExistsError('Existing comparison')
    raw.write_json(OUT/'comparison.json',dict(models=results,verified_contact=False,
                   dataset='XD-Violence online subset',test_used_for_fit=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','evaluate'])
    torch.set_num_threads(2)
    {'train':train,'evaluate':evaluate}[parser.parse_args().mode]()
