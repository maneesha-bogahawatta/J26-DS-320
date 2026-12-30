"""Learn a motion-order margin directly, with worst-clock ranking and same-source negatives."""
from pathlib import Path
import io
import torch
from torch.nn import functional as F
from src import paired_tile_trial as trial
from src.foundation_io import sha256,write_json,write_new

f,m,order,read=trial.f,trial.m,trial.order,trial.read
OUT=Path('outputs/arrow_motion_v1')


def margin(net,x):
    actual,reverse,fixed=net(torch.cat((x,order.reverse(x),order.repeat(x)))).flatten().chunk(3)
    return actual-torch.maximum(reverse,fixed)


def objective(z,count,matches):
    # Require a matched positive instant across both training clocks.
    pos=z[:count].amin(-1).amax(-1)
    neg=z[count:].amax(-1).amax(-1)
    loss=F.softplus(neg[None,:]-pos[:,None]).mean()
    if matches:
        i,j=zip(*matches)
        loss=loss+.5*F.softplus(neg[list(j)]-pos[list(i)]).mean()
    return loss+.05*(pos.square().mean()+neg.square().mean())


def fit(pos,neg,seed):
    torch.manual_seed(seed)
    net=m.network()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    matches=[(i,list(neg).index(k)) for i,k in enumerate(pos) if k in neg]
    for _ in range(60):
        batch=torch.cat([bag[torch.randint(len(bag),(6,))] for bag in [*pos.values(),*neg.values()]]).flatten(0,1)
        if torch.rand(())<.5:
            batch=m.flip(batch)
        z=margin(net,batch).reshape(-1,6,2)
        loss=objective(z,len(pos),matches)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(nets,x):
    if not len(x):
        return torch.empty(0)
    def batch(q):
        return torch.stack([.5*(margin(net,q)+margin(net,m.flip(q))) for net in nets]).mean(0)
    return torch.cat([batch(q) for q in x.split(512)])


def run():
    torch.set_num_threads(1)
    plan,_,_,labels=m.prior.fit.prepare()
    splits=[m.prior.fit.d.dt.partitions(plan,i) for i in range(5)]
    sources=m.fc.sources()
    primary=m.load()
    hashes=read(f.cache.OUT/'hashes.json')
    ids=sorted({k for train,dev,_ in splits for k in train+dev})
    shifted={}
    for k in ids:
        if sha256(f.cache.OUT/(k+'.pt'))!=hashes[k]:
            raise ValueError('Shifted data drift')
        shifted[k]=f.load(k,sources[k]['digest'])
    extras=[]
    expanded=m.OUT/'background'
    for k,h in read(expanded/'hashes.json').items():
        p=expanded/(k+'.pt')
        if any(k not in train for train,_,_ in splits) or sha256(p)!=h or labels[k] is not None:
            raise ValueError('Invalid extra')
        extras.append(torch.load(p,map_location='cpu',weights_only=True)['tiles'])
    write_json(OUT/'plan.json',dict(script=sha256(__file__),alignment=sha256(f.__file__),network=sha256(m.__file__),
        order=sha256(order.__file__),hashes=sha256(f.cache.OUT/'hashes.json'),seeds=m.SEEDS,
        primary='arrow with novelty gate added to existing player',secondary='same margin on frozen paired consistent nets',
        threshold='max of zero and both dev normal schedules plus expanded train normals',
        endpoint='first timely under both clocks, assigned controls',splits=splits))
    receipts={}
    for i,(train,dev,held) in enumerate(splits):
        if set(train)&set(dev+held) or set(dev)&set(held) or train!=f.cache.h.pc.states(i)[1]['train']:
            raise ValueError('Partition drift')
        pos,neg={},{}
        for k in train:
            if primary[k][2]!=labels[k]:
                raise ValueError('Contact drift')
            p,q=f.align(primary[k],shifted[k],labels[k])
            if p is not None:
                pos[k]=p
            if q is not None:
                neg[k]=q
        normal=torch.cat(extras+[d[k][0] for d in (primary,shifted) for k in dev if labels[k] is None])
        old,_,excluded=trial.model('consistent',i)
        if excluded!=set(train+dev):
            raise ValueError('Reference contamination')
        nets=[fit(pos,neg,seed) for seed in m.SEEDS]
        levels={tag:max(0.,float(predict(group,normal).max())) for tag,group in [('arrow',nets),('posthoc',old)]}
        buf=io.BytesIO()
        torch.save(dict(levels=levels,models=[net.state_dict() for net in nets],train=train,dev=dev,
                        reference=sha256(f.OUT/f'consistent_{i}.pt')),buf)
        path=OUT/f'fold{i}.pt'
        write_new(path,buf.getvalue())
        receipts[path.name]=sha256(path)
        print(i,len(pos),len(neg),levels,flush=True)
    write_json(OUT/'freeze.json',dict(plan=sha256(OUT/'plan.json'),models=receipts))


if __name__=='__main__':
    run()
