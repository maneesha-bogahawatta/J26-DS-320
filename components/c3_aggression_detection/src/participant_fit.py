"""Privileged participant supervision for the training partition only."""
from pathlib import Path
from zipfile import ZipFile
import io
import numpy as np
import torch
from torch.nn import functional as F
from src import participant_map as pm, motion_tile_results as ref
from src.foundation_io import sha256,write_json,write_new,write_csv

m=ref.m
read=m.read
OUT=Path('outputs/participant_map_20261226')
MODES=('unassisted','participant')


def inputs():
    data={}
    hashes=read(m.fc.ROOT/'hashes.json')
    for k,r in m.fc.sources().items():
        p=m.fc.ROOT/(k+'.npz')
        if sha256(p)!=hashes[k]:
            raise ValueError('Flow hash drift')
        times=torch.tensor(r['times'],dtype=torch.double)
        with np.load(p) as z:
            if str(z['digest'])!=r['digest'] or not np.array_equal(z['idx'],m.fc.d.extra.sf.frame_numbers(r['times'],float(z['fps']))):
                raise ValueError('Clock mismatch')
            v,ok,s=[torch.from_numpy(z[q]) for q in ('v','valid','segment')]
            ids,_,xy=m.regions(v,ok,s,times)
            data[k]=(pm.windows(v,ids),times[ids],r.get('label',{}).get('contact_s'),xy,z['idx'][ids.numpy()])
    return data


def annotations(keys,data):
    root=ref.boxes.ROOT
    audit=read(m.fc.d.OUT.parent/'redid_pair_annotation_audit_v1/results.json')
    if any(sha256(root/k)!=v for k,v in audit['archives_sha256'].items()):
        raise ValueError('Archive drift')
    rates=read(ref.boxes.TIMEBASES)['timebases']
    targets={}
    with ZipFile(root/'actions_bboxes.zip') as actions, ZipFile(root/'person_bboxes.zip') as people:
        for k in keys:
            _,t,c,_,idx=data[k]
            if c is None:
                continue
            first,_,a,_,b=min((r for r in ref.boxes.rows(actions,f'actions_annotations/{k}_act.txt',5)
                               if r[3]=='fight'),key=lambda q:int(q[0]))
            fps=rates[k]['fps_numerator']/rates[k]['fps_denominator']
            if abs(int(first)/fps-c)>1e-6 or a==b or (t>=c).any():
                raise ValueError('Publisher mismatch')
            mapping={int(n):j for j,n in enumerate(idx) if 1<=c-float(t[j])<=3}
            seen={}
            for n,x,y,w,h,kind,who in ref.boxes.rows(people,f'annotation/{k}_ann.txt',7):
                if who in (a,b) and kind=='person' and int(n) in mapping and min(int(w),int(h))>0:
                    seen.setdefault(mapping[int(n)],{})[who]=tuple(map(int,(x,y,w,h)))
            targets[k]={j:list(v.values()) for j,v in seen.items()}
    return targets


def target(rectangles):
    if not 1<=len(rectangles)<=2:
        raise ValueError('Missing or ambiguous supervision')
    p=pm.coordinates().float()*20
    boxes=torch.tensor(rectangles,dtype=torch.float)
    if (boxes[:,2:]<=0).any():
        raise ValueError('Invalid box')
    wh=(torch.minimum(p[:,None]+240,boxes[:,:2]+boxes[:,2:])-torch.maximum(p[:,None],boxes[:,:2])).relu()
    fractions=wh.prod(2)/boxes[:,2:].prod(1)
    # Reward coverage of the worse-covered participant as well as mean coverage.
    return (4*(fractions.amin(1)+fractions.mean(1))).softmax(0)


def prepare(data,train):
    ann=annotations(train,data)
    pos=[]
    neg=[]
    supervision=[]
    for k in train:
        x,t,c,_,_=data[k]
        if not len(t):
            continue
        if c is None:
            neg.append(x)
            continue
        lead=c-t
        risk=x[(lead>=1.2)&(lead<=3.2)]
        if len(risk):
            pos.append(risk)
        early=x[lead>4.2]
        if len(early):
            neg.append(early)
        if ann[k]:
            xs=x[list(ann[k])]
            ys=torch.stack([target(v) for v in ann[k].values()])
            weight=torch.tensor([len(v)/2 for v in ann[k].values()])
            supervision.append((xs,ys,weight))
    return pos,neg,supervision


def fit(groups,mode,seed):
    pos,neg,aux=groups
    torch.manual_seed(seed)
    net=pm.network()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    for step in range(60):
        batch=torch.cat([x[torch.randint(len(x),(6,))] for x in pos+neg])
        if torch.rand(())<.5:
            batch=pm.mirror(batch)
        z=pm.pool(net(batch)).reshape(-1,6).topk(2,dim=1).values.mean(1)
        p,q=z[:len(pos)],z[len(pos):]
        loss=F.softplus(q[None,:]-p[:,None]).mean()+.05*(p.square().mean()+q.square().mean())
        if mode=='participant':
            terms=[]
            for xs,ys,weights in aux:
                logits=net(xs) if step%2==0 else pm.reflect(net(pm.mirror(xs)))
                terms.append(-(F.log_softmax(logits,dim=1)*ys).sum(1).mul(weights).mean())
            loss=loss+.25*torch.stack(terms).mean()
        elif mode!='unassisted':
            raise ValueError(mode)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def run():
    torch.set_num_threads(1)
    plan,_,_,labels=m.prior.fit.prepare()
    data=inputs()
    write_json(OUT/'plan.json',dict(script=sha256(__file__),inference=sha256(pm.__file__),modes=MODES,
       seeds=m.SEEDS,primary='held pair coverage and 1-3s first alarm',calibration='development negative max',
       controls='all folds, 68',partial_weight=.5,posthoc=True))
    table=[]
    for i in range(5):
        train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
        if set(train)&set(dev+held) or set(dev)&set(held) or any(data[k][2]!=labels[k] for k in train+dev):
            raise ValueError('Split drift')
        groups=prepare(data,train)
        normal=torch.cat([data[k][0] for k in dev if labels[k] is None])
        for mode in MODES:
            nets=[fit(groups,mode,seed) for seed in m.SEEDS]
            level=float(pm.predict(nets,normal)[0].max())
            path=OUT/f'{mode}_{i}.pt'
            if not path.exists():
                buf=io.BytesIO()
                torch.save(dict(train=train,dev=dev,models=[net.state_dict() for net in nets],level=level),buf)
                write_new(path,buf.getvalue())
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved['train']!=train or saved['dev']!=dev or saved['level']!=level or any(
                not torch.equal(v,state[k]) for net,state in zip(nets,saved['models'],strict=True) for k,v in net.state_dict().items()):
                raise ValueError('Refit drift')
            row=dict(fold=i,model=mode,level=level,positives=len(groups[0]),available_sources=len(groups[2]),
                     both=sum(int((w==1).sum()) for _,_,w in groups[2]),
                     single=sum(int((w==.5).sum()) for _,_,w in groups[2]),sha=sha256(path))
            table.append(row)
            print(i,mode,level,row['both'],row['single'],flush=True)
    write_csv(OUT/'fits.csv',table)


if __name__=='__main__':
    run()
