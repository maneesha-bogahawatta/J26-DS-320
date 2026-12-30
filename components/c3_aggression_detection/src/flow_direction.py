"""Remove the order-insensitive part by subtracting scores on permuted history."""
import torch
from torch import nn
from src import flow_area_trial as a
from src.foundation_io import write_json,sha256


def margin(nets,x):
    direct=a.encode(x,'signed')
    other=direct.clone()
    other[:,:,24:]*=-1
    return torch.stack([(net(direct)-net(other)).mean(1) for net in nets]).mean(0).flatten()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    data=a.m.load()
    rows=a.read(a.OUT/'events.json')
    levels=[]
    plan,_,_,labels=a.m.prior.fit.prepare()
    extra={}
    for k,h in a.read(a.bg.OUT/'hashes.json').items():
        path=a.bg.OUT/(k+'.pt')
        if sha256(path)!=h or labels[k] is not None:
            raise ValueError('Normal drift')
        extra[k]=torch.load(path,map_location='cpu',weights_only=True)['tiles']
    for i in range(5):
        saved=a.read(a.OUT/f'signed_{i}.json')
        train,dev,held=a.m.prior.fit.d.dt.partitions(plan,i)
        if train!=saved['train'] or dev!=saved['dev'] or set(extra)-set(train):
            raise ValueError('Split drift')
        nets=[]
        for weights in saved['nets']:
            net=nn.Sequential(nn.Linear(60,16),nn.SiLU(),nn.Linear(16,1))
            net.load_state_dict({k:torch.tensor(v) for k,v in weights.items()})
            nets.append(net.eval())
        normal=torch.cat(list(extra.values())+[data[k][0] for k in dev if labels[k] is None])
        level=float(margin(nets,normal).max())
        levels.append(level)
        for r in rows:
            if r['fold']!=i:
                continue
            k=r['key']
            x,t,c,_=data[k]
            if k in train+dev or (c is not None and k not in held):
                raise ValueError('Held drift')
            z=margin(nets,x)
            r['direction']=a.m.prior.alarms(z.tolist(),t.tolist(),level)
            r['direction_union']=a.rec.merge(r['motion_only_guard'],r['direction'])
    results=a.rec.evaluate(rows,['direction','direction_union'])
    write_json(a.OUT/'direction.json',dict(code=sha256(__file__),events=rows,levels=levels,results=results,posthoc=True))
    print(results)


if __name__=='__main__':
    main()
