"""Learn source-balanced trajectories of visual concepts without boxes or new annotations."""
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from src import interaction_prompt_gate as prompt, uca_transfer_trial as u
from src.foundation_io import sha256,write_json

OUT=Path('outputs/concept_path_v1')
read=u.read
PAIRS=prompt.PAIRS+[
 ('two people pushing each other','two people hugging each other'),
 ('a person punching another person','a person reaching out to shake hands'),
 ('two people closing the distance between them','two people walking away from each other'),
 ('a moving vehicle on a road','pedestrians standing on a sidewalk'),
 ('a blurred view from a moving camera','a clear view from a stationary camera'),
 ('a group of bystanders gathering around a confrontation','a crowd waiting in a queue')]


def axes():
    vec=prompt.cb.encode([dict(text=prefix+x) for prefix in ('a photo of ','security camera footage of ')
                          for pair in PAIRS for x in pair]).reshape(2,len(PAIRS),2,-1)
    return F.normalize(F.normalize(vec[:,:,0]-vec[:,:,1],dim=2).mean(0))


def features(x,t,scene,basis):
    if len(x)!=len(t) or len(scene)!=len(t) or not len(t) or not torch.isfinite(x).all():
        raise ValueError('Invalid source')
    xt=F.normalize(x.double())@basis.T
    gap=torch.diff(torch.as_tensor(t,dtype=torch.double))
    if (gap<=0).any() or not torch.isfinite(gap).all():
        raise ValueError('Clock')
    reset=torch.tensor([True]+[a!=b or d>.6 for a,b,d in zip(scene,scene[1:],gap.tolist())])
    j=torch.arange(len(x))
    start=torch.where(reset,j,0).cummax(0).values
    # Two consecutive 0.8 s summaries and the path between adjacent observations.
    ix=torch.maximum(start[:,None],j[:,None]-torch.arange(4))
    q=xt[ix]
    recent=q[:,:2].mean(1)
    delta=recent-q[:,2:].mean(1)
    speed=(q[:,0]-q[:,1])-(q[:,2]-q[:,3])
    return torch.cat([recent,delta,speed],1),j-start>=3


def learn(cache,labels,train):
    pos,earlier,normal=[],[],[]
    for k in train:
        x,valid,t=cache[k]
        if labels[k] is None:
            if valid.any():
                normal.append(x[valid])
            continue
        lead=labels[k]-torch.tensor(t,dtype=torch.double)
        if (lead<=0).any():
            raise ValueError('Contact leakage')
        target=x[valid&(lead>=1.2)&(lead<=3.2)]
        prior=x[valid&(lead>4.2)]
        if len(target):
            pos.append(target)
        if len(prior):
            earlier.append(prior)
    if min(len(pos),len(earlier),len(normal))<3:
        raise ValueError('Insufficient training sources')
    # Per-source second moments prevent long videos dominating normalization.
    bags=pos+earlier+normal
    scale=torch.stack([x.square().mean(0) for x in bags]).mean(0).sqrt().clamp_min(.002)
    z=[(x/scale).clamp(-4,4) for x in bags]
    w=torch.zeros(len(scale),dtype=torch.double,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.025)
    for _ in range(100):
        scores=torch.stack([torch.logsumexp(x@w,0)-np.log(len(x)) for x in z])
        p,e,n=scores.split([len(pos),len(earlier),len(normal)])
        loss=.5*sum(F.softplus(neg[None,:]-p[:,None]).mean() for neg in (e,n))+.25*w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(w=w.detach().tolist(),scale=scale.tolist(),bags=[len(pos),len(earlier),len(normal)])


def predict(model,data):
    x,valid,t=data
    raw=(x/x.new_tensor(model['scale'])).clamp(-4,4)@x.new_tensor(model['w'])
    raw=raw.masked_fill(~valid,-torch.inf)
    confirmed=torch.minimum(raw,raw.roll(1))
    confirmed[0]=-torch.inf
    return confirmed


def emit(model,data):
    z=predict(model,data)
    return u.rec.merge([float(t) for t,b in zip(data[2],z>model['threshold']) if b])


def run():
    torch.set_num_threads(1)
    plan,_,bank,labels=u.tr.fit.prepare()
    bank.update(u.tr.fit.d.backgrounds())
    basis=axes()
    hashes=read(u.tr.pc.fc.ROOT/'hashes.json')
    cache={}
    for k,(x,t) in bank.items():
        path=u.tr.pc.fc.ROOT/(k+'.npz')
        if sha256(path)!=hashes[k]:
            raise ValueError('Source drift')
        with np.load(path) as z:
            cache[k]=(*features(x,t,z['segment'].tolist(),basis),t)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),pairs=PAIRS,axes=basis.tolist(),
        training='Re-DID source folds with pooled earlier and normal rivals',
        calibration='max confirmed normal train and dev',external='UCF short fold zero',
        threshold_fitted_on_external=False,endpoint='first warning before proxy'))
    models=[]
    for i in range(5):
        train,dev,held=u.tr.fit.d.dt.partitions(plan,i)
        if set(train)&set(dev+held) or set(dev)&set(held):
            raise ValueError('Fold overlap')
        model=learn(cache,labels,train)
        model['threshold']=max(float(predict(model,cache[k]).max()) for k in train+dev if labels[k] is None)
        model.update(train=train,dev=dev)
        models.append(model)
    write_json(OUT/'heads.json',models)
    rows=read(u.rec.OUT/'events.json')
    for r in rows:
        k,i=r['key'],r['fold']
        if k in models[i]['train']+models[i]['dev']:
            raise ValueError('Evaluation overlap')
        r['concept']=emit(models[i],cache[k])
        r['combined']=u.rec.merge(r['concept'],r['motion_only_guard'])
    summary=u.rec.evaluate(rows,['motion_only_guard','concept','combined'])
    write_json(OUT/'results.json',dict(rows=rows,summary=summary))
    print(summary)


if __name__=='__main__':
    run()
