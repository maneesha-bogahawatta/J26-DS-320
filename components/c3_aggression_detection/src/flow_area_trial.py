"""Detector-free cross-region motion path areas, with reversal-blind control."""
import torch
from torch import nn
from torch.nn import functional as F
from src import dyad_area_trial as trial, motion_tile_background as bg
from src.foundation_io import sha256,write_json

read,rec,m=trial.read,trial.rec,bg.m
OUT=trial.OUT/'flow'
MODES=('magnitude','signed')


def encode(x,mode):
    if mode not in MODES or x.shape[1:]!=(9,12,12) or not torch.isfinite(x).all():
        raise ValueError('Tile')
    v=x.reshape(-1,3,3,12,12)
    left,right=v.split(6,dim=-1)
    def summary(p,d):
        q=p.mean(-1).reshape(len(p),3,3,2,6).mean(-1)
        return torch.cat((d*q[:,:,0],q[:,:,1],q[:,:,2]),-1)
    a,b=summary(left,1),summary(right,-1)
    def join(a,b):
        # Signed area between two channels centred at their initial point.
        da,db=a.diff(dim=1),b.diff(dim=1)
        area=da[:,0,:,None]*db[:,1,None,:]-da[:,1,:,None]*db[:,0,None,:]
        feature=area if mode=='signed' else area.abs()
        return torch.cat((a.mean(1),b.mean(1),da.abs().sum(1),db.abs().sum(1),feature.flatten(1)),1)
    return torch.stack([join(a,b),join(b,a)],1)


def fit(groups,seed):
    torch.manual_seed(seed)
    pos,neg=groups
    net=nn.Sequential(nn.Linear(60,16),nn.SiLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    for _ in range(60):
        x=torch.cat([v[torch.randint(len(v),(6,))] for v in pos+neg])
        z=net(x).mean(1).reshape(-1,6).topk(2,dim=1).values.mean(1)
        p,q=z[:len(pos)],z[len(pos):]
        loss=F.softplus(q[None,:]-p[:,None]).mean()+.05*(p.square().mean()+q.square().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def run():
    torch.set_num_threads(1)
    write_json(OUT/'plan.json',dict(script=sha256(__file__),primary='signed',seeds=m.SEEDS,
        calibration='max dev normals and expanded train sections',exploratory=True,
        fields=sha256(m.fc.ROOT/'hashes.json'),normal=sha256(bg.OUT/'hashes.json'),
        reference=sha256(trial.OUT/'events.json')))
    data=m.load()
    rows=read(trial.OUT/'events.json')
    plan,_,_,labels=m.prior.fit.prepare()
    extra={}
    for k,h in read(bg.OUT/'hashes.json').items():
        path=bg.OUT/(k+'.pt')
        if sha256(path)!=h or labels[k] is not None:
            raise ValueError('Background drift')
        extra[k]=torch.load(path,map_location='cpu',weights_only=True)['tiles']
    levels=[]
    for mode in MODES:
        bank={k:(encode(x,mode),t,c,xy) for k,(x,t,c,xy) in data.items()}
        more=encode(torch.cat(list(extra.values())),mode)
        for i in range(5):
            train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
            if set(extra)-set(train) or set(train)&set(dev+held) or set(dev)&set(held):
                raise ValueError('Leakage')
            groups=m.bags(bank,train)
            nets=[fit(groups,seed) for seed in m.SEEDS]
            @torch.no_grad()
            def score(x):
                return torch.stack([net(x).mean(1) for net in nets]).mean(0).flatten()
            level=float(score(torch.cat([more]+[bank[k][0] for k in dev if labels[k] is None])).max())
            levels.append(dict(fold=i,mode=mode,level=level))
            write_json(OUT/f'{mode}_{i}.json',dict(train=train,dev=dev,level=level,
                nets=[{k:v.tolist() for k,v in net.state_dict().items()} for net in nets]))
            for r in rows:
                if r['fold']!=i:
                    continue
                k=r['key']
                x,t,c,_=bank[k]
                if k in train+dev or c!=r['contact'] or (c is not None and k not in held):
                    raise ValueError('Held drift')
                r[mode]=m.prior.alarms(score(x).tolist(),t.tolist(),level)
                r[mode+'_union']=rec.merge(r['motion_only_guard'],r[mode])
                if c is not None:
                    r['flow_available']=bool(((c-t>=1)&(c-t<=3)).any())
    results=rec.evaluate(rows,['V1','motion_only_guard',*MODES,*[n+'_union' for n in MODES]])
    write_json(OUT/'events.json',rows)
    report=dict(results=results,levels=levels,available=sum(r.get('flow_available',False) for r in rows))
    write_json(OUT/'report.json',report)
    print(report)


if __name__=='__main__':
    run()
