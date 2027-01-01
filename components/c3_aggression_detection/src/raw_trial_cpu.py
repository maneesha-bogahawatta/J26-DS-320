"""Independent CPU research study. No checkpoint loading or learned input cache."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.raw_trial_inputs import LOCK, REFERENCE, ROOT
from src.foundation_io import sha256, write_json
from src.compare_first_contact import replay


def read(path):
    return json.loads(path.read_text())


def windows(images):
    x = images.astype(np.float32)/255
    delta = np.diff(x,axis=0)
    level = delta.mean((1,2),keepdims=True)
    spatial = np.abs(np.diff(x,axis=2,prepend=x[:,:,:1]))
    def stats(m):
        blocks = m.reshape(len(m),6,8,10,8).mean((2,4)).reshape(len(m),60)
        sorted_v = np.sort(blocks,axis=1)
        return np.column_stack([sorted_v[:,[10,30,45,52,56,58,59]],blocks.std(1)])
    a = np.abs(delta-level)
    b = np.abs(np.diff(spatial,axis=0))
    features = np.concatenate([stats(a),stats(b),stats(a/(.05+spatial[1:])),
                               np.abs(level[:,0,:])],axis=1)
    return np.lib.stride_tricks.sliding_window_view(features,6,axis=0)[::2].copy()


def image_windows(images):
    a = images.astype(np.float32).reshape(len(images),16,3,20,4).mean((2,4))/255
    z = np.diff(a,axis=0)
    z -= z.mean((1,2),keepdims=True)
    stack = np.lib.stride_tricks.sliding_window_view(z,6,axis=0)[::2].transpose(0,3,1,2)
    return np.concatenate([stack,np.abs(stack)],axis=1).copy()


def load(rows,role,spatial=False):
    hashes = read(ROOT/(role+'.json'))
    contexts,labels,values,targets = [],{},{},{}
    for r in rows:
        if r['role']!=role:
            continue
        key = r['key']
        path = ROOT/'samples'/(key+'.npz')
        if sha256(path)!=hashes[key]:
            raise ValueError('Sample digest mismatch')
        with np.load(path,allow_pickle=False) as d:
            times = d['seconds'][6::2]
            matrix = (image_windows if spatial else windows)(d['frames'])
        if len(matrix)!=len(times) or not np.isfinite(matrix).all() or np.any(np.diff(times)<=0):
            raise ValueError('Invalid source '+key)
        contexts.append(dict(video_id=key,start=r['start'],end=r['end'],
                             records=[dict(t_s=float(t),segment_id=0) for t in times]))
        labels[key] = dict(contact_s=r['onset'],frame_interval_s=0.,kind='weak_ubi')
        values[key] = torch.from_numpy(matrix)
        if role=='fit':
            target = np.zeros(len(times),dtype=np.int64)
            if r['onset'] is not None:
                lead = r['onset']-times
                target[lead<3.2]=-1
                target[(lead>=1.1)&(lead<=2.9)]=1
            targets[key]=torch.from_numpy(target)
    return contexts,labels,values,targets


class TemporalNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,width,1))
        self.register_buffer('scale',torch.ones(1,width,1))
        self.network=nn.Sequential(nn.Conv1d(width,32,3),nn.GELU(),nn.Dropout(.2),
            nn.Conv1d(32,16,3),nn.GELU(),nn.Flatten(),nn.Linear(32,1))

    def forward(self,x):
        return self.network(((x-self.mean)/self.scale).clamp(-5,5)).flatten()


class ImageNetSmall(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,width,1,1))
        self.register_buffer('scale',torch.ones(1,width,1,1))
        self.conv=nn.Sequential(nn.Conv2d(width,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.MaxPool2d(2),nn.Conv2d(16,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,16,3,padding=1),nn.SiLU())
        self.output=nn.Sequential(nn.Dropout(.3),nn.Linear(32,1))

    def forward(self,x):
        z=self.conv(((x-self.mean)/self.scale).clamp(-6.,6.))
        return self.output(torch.cat((z.mean((2,3)),z.amax((2,3))),1)).flatten()


def fit(samples,seed,*,factory=None):
    torch.manual_seed(seed)
    _,labels,values,targets=samples
    parts=[]
    for group in ('positive','within','control'):
        chunks=[]
        for key,arr in values.items():
            if (labels[key]['contact_s'] is None)!=(group=='control'):
                continue
            chosen=arr[targets[key]==int(group=='positive')]
            if len(chosen):
                chunks.append(chosen)
        parts.append(torch.cat(chunks))
    spatial=parts[0].ndim==4
    constructor = factory or (ImageNetSmall if spatial else TemporalNet)
    net=constructor(parts[0].shape[1])
    train=torch.cat(parts)
    dims=(0,2,3) if spatial else (0,2)
    net.mean.copy_(train.mean(dims,keepdim=True))
    net.scale.copy_(train.std(dims,keepdim=True).clamp_min(.001))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    y = torch.cat([torch.ones(64),torch.zeros(64)])
    for _ in range(240):
        x=torch.cat([part[torch.randint(len(part),(n,))] for part,n in zip(parts,(64,32,32))])
        if spatial:
            flip=torch.rand(len(x))<.5
            x[flip]=x[flip].flip(-1)
        loss=nn.functional.binary_cross_entropy_with_logits(net(x),y)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval(),[len(a) for a in parts]


@torch.inference_mode()
def predict(nets,source):
    _,_,values,_=source
    x=torch.cat(list(values.values()))
    scores=torch.cat([torch.stack([net(block) for net in nets]).mean(0).sigmoid()
                      for block in x.split(256)])
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid predictions')
    return [v.tolist() for v in scores.split([len(m) for m in values.values()])]


def summarize(rows):
    positives=[r for r in rows if r['contact_s'] is not None]
    negatives=[r for r in rows if r['contact_s'] is None]
    leads=[r['contact_s']-r['warnings'][0] for r in positives if r['warnings']]
    count=sum(1-1e-8<=t<=3+1e-8 for t in leads)
    seconds=sum(r['end_s']-r['start_s'] for r in negatives)
    alarms=sum(len(r['warnings']) for r in negatives)
    return dict(events=len(positives),timely=count,recall=count/len(positives),
                premature=sum(t>3+1e-8 for t in leads),late=sum(t<1-1e-8 for t in leads),
                silent=len(positives)-len(leads),stable=sum(1.1<=t<=2.9 for t in leads),
                controls=len(negatives),control_seconds=seconds,false_alarms=alarms,
                per_hour=3600*alarms/seconds)


def evaluate(source,scores,level):
    report,_=replay(source[0],scores,source[1],level,scene_identity=True)
    return summarize(report['sources']),report['sources']


def select(dev,scores,max_alarms=0):
    grid=[]
    for i in range(30,101):
        stats,_=evaluate(dev,scores,i/100)
        grid.append(dict(level=i/100,**stats))
    eligible=[r for r in grid if r['false_alarms']<=max_alarms]
    choice=max(eligible,key=lambda r:(r['timely'],r['stable'],-r['false_alarms'],-r['premature'],-r['level']))
    return choice,grid


def run(out,spatial=False):
    if out.exists():
        raise FileExistsError(out)
    plan = read(ROOT/'plan.json')
    if sha256(LOCK)!=plan['locked'] or sha256(REFERENCE)!=plan['reference']:
        raise ValueError('Manifest changed')
    rows=plan['rows']
    training,dev=[load(rows,k,spatial) for k in ('fit','dev')]
    nets=[]
    for seed in (103,211,307):
        model,sizes=fit(training,seed)
        nets.append(model)
        print('CPU fit complete',seed,sizes,flush=True)
    choice,grid=select(dev,predict(nets,dev),int(spatial))
    print('Development',choice,flush=True)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'development.json',dict(choice=choice,grid=grid,training_counts=sizes))
    with (out/'scratch.pt').open('xb') as stream:
        torch.save(dict(spatial=spatial,states=[net.state_dict() for net in nets],level=choice['level'],
                        plan=sha256(ROOT/'plan.json'),weak_labels=True),stream)
    test=load(rows,'eval',spatial)
    stats,events=evaluate(test,predict(nets,test),choice['level'])
    prior=read(REFERENCE)
    summary={}
    def source_set(records):
        return {(r['source'],r['start_s'],r['end_s'],r.get('proxy_time_s',r.get('contact_s'))) for r in records}
    for name in ('V1','crossfit'):
        subset=prior[name]['UBI']
        if source_set(subset['records'])!=source_set(events) or len(events)!=len(subset['records']):
            raise ValueError('Unpaired evaluation')
        new=summarize([dict(r,contact_s=r['proxy_time_s']) for r in subset['records']])
        if any(new[k]!=subset['stats'][k] for k in ('timely','control_seconds','false_alarms')):
            raise ValueError('Archived reference mismatch')
        summary[name]=new
    for r in events:
        r['proxy_time_s']=r.pop('contact_s')
    summary['scratch']=stats
    write_json(out/'comparison.json',dict(summary=summary,records=events,
               verified_contact=False,archived_references=True,locked_test_used=False))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'run')
    torch.set_num_threads(3)
    parser.add_argument('--spatial',action='store_true')
    args=parser.parse_args()
    run(args.out,args.spatial)
