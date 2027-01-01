"""Detector-free causal motion crops and source-level multiple-instance learning."""
import io
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from src import field_cache as fc, transition_rescue as prior
from src.foundation_io import sha256,write_json,write_new

OUT=Path('outputs/motion_tiles_20261225')
read=fc.d.read
SEEDS=(7,17,27)


def regions(v,valid,scene,times):
    if v.shape!=(len(times),18,32,2) or not torch.isfinite(v).all():
        raise ValueError('Bad flow')
    if not torch.isfinite(times).all() or (times.diff()<=0).any():
        raise ValueError('Clock')
    # Require three consecutive measured observations from the same shot.
    ids=torch.arange(2,len(v))
    good=valid.unfold(0,3,1).all(1) & (scene[2:]==scene[:-2]) & (times.diff().unfold(0,2,1).amax(1)<=.6)
    ids=ids[good]
    # Local directional disagreement discounts uniform background translation.
    u=torch.asinh(v.permute(0,3,1,2).float().clamp(-128,128)/12.)
    mag=u.norm(dim=1,keepdim=True)
    local=F.avg_pool2d(mag,6,1)-F.avg_pool2d(u,6,1).norm(dim=1,keepdim=True)
    energy=(local+.15*F.avg_pool2d(mag,6,1)).clamp_min(0)
    ix=ids[:,None]+torch.arange(-2,1)
    heat=energy[ix].mean(1).flatten(1)
    peak=heat.argmax(1)
    y=(peak//27-3).clamp(0,6)
    x=(peak%27-3).clamp(0,20)
    use=heat.amax(1)>1e-5
    ix,y,x=ix[use],y[use],x[use]
    bank=torch.cat([u,mag],1).unfold(2,12,1).unfold(3,12,1)
    tiles=bank[ix,:,y[:,None],x[:,None]].reshape(-1,9,12,12)
    return ids[use],tiles,torch.stack((x,y),1)


def load():
    sources=fc.sources()
    checks=read(fc.ROOT/'hashes.json')
    data={}
    for k,r in sources.items():
        path=fc.ROOT/(k+'.npz')
        if sha256(path)!=checks[k]:
            raise ValueError('Hash mismatch '+k)
        with np.load(path) as z:
            if str(z['digest'])!=r['digest'] or not np.array_equal(z['idx'],fc.d.extra.sf.frame_numbers(r['times'],float(z['fps']))):
                raise ValueError('Timebase mismatch')
            v,ok,s=[torch.from_numpy(z[a]) for a in ('v','valid','segment')]
        t=torch.tensor(r['times'],dtype=torch.double)
        idx,x,xy=regions(v,ok,s,t)
        data[k]=(x,t[idx],r.get('label',{}).get('contact_s'),xy)
    return data


def flip(x):
    out=x.flip(-1)
    out[:,::3]*=-1
    return out


def network():
    return nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(9,12,3,padding=1),nn.SiLU(),
                         nn.Conv2d(12,12,3),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(12,1))


def bags(data,train):
    targets=[]
    rivals=[]
    for k in train:
        x,t,c,_=data[k]
        if not len(x):
            continue
        if c is None:
            rivals.append(x)
        else:
            if t.max()>=c:
                raise ValueError('Contact leakage')
            lead=c-t
            risk=x[(lead>=1.2)&(lead<=3.2)]
            if len(risk):
                targets.append(risk)
            early=x[lead>4.2]
            if len(early):
                rivals.append(early)
    if not targets or not rivals:
        raise ValueError('Insufficient bags')
    return targets,rivals


def fit(groups,seed):
    torch.manual_seed(seed)
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    pos,neg=groups
    # A fixed draw per source limits the influence of long recordings.
    for _ in range(60):
        batches=[x[torch.randint(len(x),(6,))] for x in pos+neg]
        batch=torch.cat(batches)
        if torch.rand(())<.5:
            batch=flip(batch)
        z=net(batch).reshape(-1,6)
        peaks=z.topk(2,dim=1).values.mean(1)
        p,q=peaks[:len(pos)],peaks[len(pos):]
        loss=F.softplus(q[None,:]-p[:,None]).mean()+.05*(p.square().mean()+q.square().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(nets,x):
    if not len(x):
        return torch.empty(0)
    return torch.stack([.5*(net(x)+net(flip(x))) for net in nets]).mean(0).flatten()


def main():
    torch.set_num_threads(1)
    plan,_,_,labels=prior.fit.prepare()
    data=load()
    write_json(OUT/'plan.json',dict(script=sha256(__file__),fields=sha256(fc.ROOT/'hashes.json'),seeds=SEEDS,
          calibration='maximum development negative',lead=[1.2,3.2],frames=3,primary='tile',experimental=True))
    trials=read(prior.OUT/'events.json')
    rows=[]
    for i in range(5):
        train,dev,held=prior.fit.d.dt.partitions(plan,i)
        if set(train)&set(dev+held) or any(data[k][2]!=labels[k] for k in train+dev):
            raise ValueError('Training split')
        groups=bags(data,train)
        nets=[fit(groups,seed) for seed in SEEDS]
        peaks={k:float(predict(nets,data[k][0]).max()) for k in dev if labels[k] is None and len(data[k][0])}
        level=max(peaks.values())
        buf=io.BytesIO()
        torch.save(dict(models=[net.state_dict() for net in nets],level=level,train=train,dev=dev),buf)
        path=OUT/f'fold{i}.pt'
        if not path.exists():
            write_new(path,buf.getvalue())
        check=torch.load(path,weights_only=True,map_location='cpu')
        if (check['train']!=train or check['dev']!=dev or check['level']!=level or
            any(not torch.equal(v,m[k]) for net,m in zip(nets,check['models'],strict=True) for k,v in net.state_dict().items())):
            raise ValueError('Refit drift')
        print(i,len(groups[0]),len(groups[1]),level,flush=True)
        for r in trials:
            if r['fold']!=i:
                continue
            k=r['key']
            x,t,c,xy=data[k]
            if k in train+dev or c!=r['contact'] or (c is not None and (k not in held or (t>=c).any())):
                raise ValueError('Held data mismatch '+k)
            vals=predict(nets,x).tolist()
            alerts=prior.alarms(vals,t.tolist(),level)
            rows.append(dict(r,tile=alerts,times=t.tolist(),values=vals,level=level,xy=xy.tolist()))
    if len(rows)!=366:
        raise ValueError('Incomplete replay')
    write_json(OUT/'events.json',rows)


if __name__=='__main__':
    main()
