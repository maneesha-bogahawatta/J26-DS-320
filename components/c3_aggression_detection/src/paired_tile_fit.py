"""Fit paired multiple-instance ranking heads. Pairing is confined to training."""
import io
import torch
from torch.nn import functional as F
from src import paired_tile_cache as cache
from src.foundation_io import sha256,write_json,write_new

m,read=cache.m,cache.read
OUT=cache.OUT/'fit'
MODES=('augmentation','consistent')


def load(k,digest):
    path=cache.OUT/(k+'.pt')
    q=torch.load(path,weights_only=True,map_location='cpu')
    if q['digest']!=digest or len(q['times'])!=len(q['x']) or len(q['novel'])!=len(q['times']):
        raise ValueError('Source or time mismatch')
    return q['x'],torch.tensor(q['times'],dtype=torch.double),torch.tensor(q['novel'],dtype=torch.bool)


def align(a,b,contact):
    x,t=a[:2]
    y,u=b[:2]
    if len(t)!=len(x) or len(u)!=len(y) or not torch.isfinite(t).all() or not torch.isfinite(u).all():
        raise ValueError('Invalid clock')
    if contact is not None and ((t>=contact).any() or (u>=contact).any()):
        raise ValueError('Contact leakage')
    if (t.diff()<=0).any() or (u.diff()<=0).any():
        raise ValueError('Time order')
    # One-to-one matching within a quarter second, even when a tile is missing.
    i=j=0
    pairs=[]
    while i<len(t) and j<len(u):
        delta=float(t[i]-u[j])
        if abs(delta)<=.25+1e-8:
            pairs.append((i,j))
            i+=1
            j+=1
        elif delta<0:
            i+=1
        else:
            j+=1
    if not pairs:
        return None,None
    left,right=map(list,zip(*pairs))
    z=torch.stack((x[left],y[right]),1)
    if contact is None:
        return None,z
    lead=contact-torch.stack([t[left],u[right]],1)
    risk=z[((lead>=1.2)&(lead<=3.2)).all(1)]
    early=z[(lead>4.2).all(1)]
    return (risk if len(risk) else None),(early if len(early) else None)


def objective(z,n,mode):
    # Each source has two bags of six synchronized samples.
    peaks=z.topk(2,dim=1).values.mean(1)
    pos,neg=peaks[:n],peaks[n:]
    if mode=='augmentation':
        loss=F.softplus(neg[None,:,:]-pos[:,None,:]).mean()
    elif mode=='consistent':
        # The weaker peak in a positive bag must outrank the stronger negative.
        loss=F.softplus(neg.amax(1)[None,:]-pos.amin(1)[:,None]).mean()
        loss=loss+.1*F.smooth_l1_loss(z[:,:,0],z[:,:,1])
    else:
        raise ValueError(mode)
    return loss+.05*(pos.square().mean()+neg.square().mean())


def fit(pos,neg,mode,seed):
    if not pos or not neg:
        raise ValueError('Missing bag')
    torch.manual_seed(seed)
    net=m.network()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    for _ in range(60):
        batch=torch.cat([z[torch.randint(len(z),(6,))] for z in pos+neg]).flatten(0,1)
        if torch.rand(())<.5:
            batch=m.flip(batch)
        scores=net(batch).reshape(-1,6,2)
        loss=objective(scores,len(pos),mode)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def run():
    torch.set_num_threads(1)
    if read(cache.OUT/'plan.json')['code']!=sha256(cache.__file__):
        raise ValueError('Cache script drift')
    plan,_,_,labels=m.prior.fit.prepare()
    primary=m.load()
    sources=m.fc.sources()
    splits=[m.prior.fit.d.dt.partitions(plan,i) for i in range(5)]
    ids=sorted({k for train,dev,_ in splits for k in train+dev})
    shifted={k:load(k,sources[k]['digest']) for k in ids}
    expanded=m.OUT/'background'
    extras=[]
    for k,h in read(expanded/'hashes.json').items():
        p=expanded/(k+'.pt')
        if any(k not in train for train,_,_ in splits) or sha256(p)!=h or labels[k] is not None:
            raise ValueError('Invalid normal training source')
        extras.append(torch.load(p,map_location='cpu',weights_only=True)['tiles'])
    write_json(OUT/'plan.json',dict(code=sha256(__file__),primary='consistent',modes=MODES,
        training={k:sha256(cache.OUT/(k+'.pt')) for k in ids},seeds=m.SEEDS,
        calibration='maximum dev normal across both clocks and expanded training normals',
        comparison='both schedules with same original motion gate, assigned controls, frame clock',
        endpoint='timely first warnings on both schedules',exploratory=True))
    for i,(train,dev,held) in enumerate(splits):
        if set(train)&set(dev+held) or set(dev)&set(held) or train!=cache.h.pc.states(i)[1]['train']:
            raise ValueError('Split overlap')
        pos,neg={},{}
        for k in train:
            if primary[k][2]!=labels[k]:
                raise ValueError('Contact provenance')
            p,q=align(primary[k],shifted[k],labels[k])
            if p is not None:
                pos[k]=p
            if q is not None:
                neg[k]=q
        normal=torch.cat(extras+[d[k][0] for d in (primary,shifted) for k in dev if labels[k] is None])
        for mode in MODES:
            nets=[fit(list(pos.values()),list(neg.values()),mode,seed) for seed in m.SEEDS]
            level=float(m.predict(nets,normal).max())
            path=OUT/f'{mode}_{i}.pt'
            state=dict(train=train,dev=dev,level=level,models=[net.state_dict() for net in nets],
                       positive={k:len(z) for k,z in pos.items()},negative={k:len(z) for k,z in neg.items()})
            if not path.exists():
                buf=io.BytesIO()
                torch.save(state,buf)
                write_new(path,buf.getvalue())
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if (saved['level']!=level or saved['train']!=train or saved['dev']!=dev
                or any(not torch.equal(v,a[k]) for a,b in zip(saved['models'],state['models'],strict=True) for k,v in b.items())):
                raise ValueError('Model drift')
            print(i,mode,len(pos),len(neg),level,flush=True)


if __name__=='__main__':
    run()
