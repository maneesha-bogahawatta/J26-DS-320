"""First-crossing training under a distribution of delivery delays. CPU only."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src import actor_student as student, direction_trial as dt, approach_extra as extra
from src import entry_memory as mem
from src.foundation_io import sha256, write_csv, write_json

OUT = Path('outputs/delivery_training_20261223')
BASE = mem.tr.ind.ROOT
read = mem.tr.read
MODES = {'zero': (0.,), 'delayed': (.1,.2,.3)}


def features(x, axes):
    # Frame-wise CLIP projections relative to the same recording. No absolute clock or scene offset.
    x = F.normalize(x.double())
    z = x @ axes.T
    lag = dt.sp.history
    short = (z+lag(z,1))*.5
    past = sum(lag(z,j) for j in range(2,12))/10
    speed = torch.stack([(x-lag(x,j)).norm(dim=1) for j in (1,3,6)],1)
    return torch.cat((short-past,z-lag(z,1),speed,speed-lag(speed,2)),1)


def masks(times, contact, delays):
    delivered = times[None,:]+times.new_tensor(delays)[:,None]
    lead = contact-delivered
    return lead>3., (lead>=1.) & (lead<=3.)


def first_probability(before, through):
    # Shared logistic random threshold for an entire recording. The first crossing
    # is timely iff the threshold exceeds all earlier scores but not the new peak.
    return (torch.sigmoid(through)-torch.sigmoid(before)).clamp_min(0.)


def loss(scores, early, target, controls):
    def peak(mask):
        return scores[:,None,:].masked_fill(~mask,-60.).amax(2)
    left = peak(early)
    right = peak(target)
    prob = first_probability(left,right)
    # The margin term supplies gradient even if the target peak is below the prefix.
    risk = 1-prob + .25*F.softplus(1+left-right)
    neg = F.softplus(left[controls,0])
    return risk[~controls].mean() + .5*neg.mean() + .5*neg.max()


def crossing_loss(scores, early, target, controls):
    """Stable negative log mass with a finite penalty for misordered peaks."""
    def peak(mask):
        return scores[:,None,:].masked_fill(~mask,-60.).amax(2)
    left = peak(early)
    right = peak(target)
    gap = right-left
    # For gap >= 1 this equals -log(sigmoid(right)-sigmoid(left)).
    # Below that point use the tangent of the log barrier, including gap <= 0.
    barrier = -torch.log(-torch.expm1(-gap.clamp_min(1.))) + (1.-gap).clamp_min(0.)/np.expm1(1.)
    risk = F.softplus(-right)+F.softplus(left)+barrier
    neg = F.softplus(left[controls,0])
    return risk[~controls].mean()+.5*neg.mean()+.5*neg.max()


def fit(bank, labels, keys, delays, objective=loss):
    xs = [bank[k] for k in keys]
    pad = torch.nn.utils.rnn.pad_sequence
    center = torch.stack([x.mean(0) for x in xs]).mean(0)
    scale = torch.stack([((x-center)**2).mean(0) for x in xs]).mean(0).sqrt().clamp_min(1e-5)
    x = ((pad(xs,batch_first=True)-center)/scale).clamp(-5,5)
    early,target,controls = [],[],[]
    for k in keys:
        times,contact = labels[k]
        controls.append(contact is None)
        a,b = masks(times,float('inf') if contact is None else contact,delays)
        if contact is not None and not b.any(1).all():
            raise ValueError('No training window '+k)
        early.append(a.T)
        target.append(b.T)
    e,t = [pad(y,batch_first=True).transpose(1,2) for y in (early,target)]
    normal = torch.tensor(controls)
    w = x.new_zeros(x.size(2))
    w[0]=.5
    w.requires_grad_()
    bias=x.new_tensor(-2.,requires_grad=True)
    opt=torch.optim.Adam([w,bias],lr=.035)
    for _ in range(150):
        opt.zero_grad()
        obj = objective(x@w+bias,e,t,normal)+.04*w.square().sum()
        obj.backward()
        opt.step()
    return dict(center=center,scale=scale,weight=w.detach(),bias=bias.detach())


def score(x,model):
    s=((x-model['center'])/model['scale']).clamp(-5,5)@model['weight']+model['bias']
    if not torch.isfinite(s).all():
        raise ValueError('Nonfinite')
    return s


def alarms(times,values,level):
    out=[]
    for t,s in zip(times,values,strict=True):
        if s>level and (not out or t-out[-1]>=5.-1e-9):
            out.append(t)
    return out


def backgrounds():
    # Different archives store timestamps as either seconds or original frame numbers.
    data={}
    for r in read(extra.OUT/'protocol.json')['inputs']:
        k=r['key']
        with np.load(extra.OUT/(k+'.npz'),allow_pickle=False) as z:
            if str(z['source'])!=r['digest'] or str(z['model'])!=extra.sf.HASHES['vision'] or not np.array_equal(z['times'],r['times']):
                raise ValueError(k)
            data[k]=(torch.from_numpy(z['x']),r['times'])
    checks={r['key']:r['features'] for r in read(BASE/'actor.json')}
    for stage in range(3):
        for c in read(mem.tr.ind.ec.ctl.ROOT/str(stage)/'inputs/benchmark.json')['contexts']:
            k=c['video_id']
            p=BASE/(k+'.npz')
            if sha256(p)!=checks[k]:
                raise ValueError(k)
            with np.load(p,allow_pickle=False) as z:
                if str(z['digest'])!=c['content_sha256'] or not np.array_equal(z['indices'],[v['source_frame_number'] for v in c['records']]):
                    raise ValueError(k)
                data[k]=(torch.from_numpy(z['x']),[v['t_s'] for v in c['records']])
    for r in read(mem.OUT/'controls.json')['records']:
        k=r['key']
        p=mem.OUT/(k+'.npz')
        if sha256(p)!=r['digest']:
            raise ValueError(k)
        with np.load(p,allow_pickle=False) as z:
            data[k]=(torch.from_numpy(z['x']),(z['idx']/z['fps']).tolist())
    if len(data)!=60:
        raise ValueError('Control count')
    return data


def summary(rows):
    table=[]
    pos=[r for r in rows if r['cohort']=='fight']
    neg=[r for r in rows if r['cohort'] in ('main','extra','fresh')]
    more=[r for r in rows if r['cohort']=='actor_only']
    if (len(pos),len(neg),len(more))!=(26,68,19) or len(set(r['key'] for r in rows))!=113:
        raise ValueError('Paired cohorts')
    for m in ('V1','veto','actor_veto',*MODES):
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        count=sum(len(r[m]) for r in neg)
        for d in (0.,.1,.2,.3):
            hit=sum(1<=v-d<=3 for v in leads)
            table.append(dict(method=m,delay=d,hits=hit,recall=hit/len(pos),
                premature=sum(v-d>3 for v in leads),late=sum(v-d<1 for v in leads),
                silent=len(pos)-len(leads),alarms=count,per_hour=count*3600/sum(r['seconds'] for r in neg),
                additional=sum(len(r[m]) for r in more) if m not in ('V1','veto') else None))
    return table


def run(out,objective):
    torch.set_num_threads(1)
    _,plan,_,cache,_,_=dt.prepare()
    ref=BASE/'burst_full/records.json'
    records=read(ref)
    veto={r['key']:r['alarms'] for r in read(BASE/'burst_full/veto/decisions.json')['records']}
    write_json(out/'plan.json',dict(source=sha256(ref),script=sha256(__file__),folds=plan['folds'],loss=objective.__name__,
        modes=MODES,primary='delayed',evaluation_delay=.2,threshold='strictly above peak development negative',
        cooldown=5,exploratory=True))
    labels={k:(torch.tensor([r['t_s'] for r in c['records']],dtype=torch.double),label['contact_s'])
            for k,(c,_,_,label) in cache.items()}
    text=torch.load(dt.OUT/'axes.pt',map_location='cpu',weights_only=True)
    held={}
    for i in range(5):
        train,dev,test=dt.partitions(plan,i)
        used,axes=student.learn(train,cache)
        directions=torch.cat([axes['contrast'][None],text],0)
        bank={k:features(cache[k][2],directions) for k in train+dev}
        models={}
        for name,delays in MODES.items():
            model=fit(bank,labels,train,delays,objective)
            model['level']=max(score(bank[k],model).max().item() for k in dev if labels[k][1] is None)
            models[name]=model
        path=out/f'fold{i}.pt'
        if not path.exists():
            torch.save(dict(directions=directions,train=train,dev=dev,used=used,models=models),path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        if train!=state['train'] or dev!=state['dev'] or not torch.equal(state['directions'],directions):
            raise ValueError('Checkpoint mismatch')
        for name,m in models.items():
            if any(not torch.equal(torch.as_tensor(v),torch.as_tensor(state['models'][name][k])) for k,v in m.items()):
                raise ValueError('Refit mismatch')
        for k in test:
            if k in held:
                raise ValueError('Repeated fold')
            held[k]=i
    controls=backgrounds()
    if set(controls)&set(cache) or set(controls)|set(held)!={r['key'] for r in records}:
        raise ValueError('Unexpected overlap')
    output=[]
    for r in records:
        k=r['key']
        i=held.get(k,0)
        state=torch.load(out/f'fold{i}.pt',map_location='cpu',weights_only=True)
        if k in state['train']+state['dev']:
            raise ValueError('Fit leakage')
        if k in held:
            x,times=cache[k][2],labels[k][0].tolist()
            if labels[k][1]!=r['contact']:
                raise ValueError('Contact mismatch')
        else:
            x,times=controls[k]
        z=features(x,state['directions'])
        if len(times)!=len(z) or np.any(np.diff(times)<=0):
            raise ValueError('Time mismatch')
        row={key:r[key] for key in ('key','cohort','seconds','contact','V1')}
        row.update(fold=i,veto=veto[k],actor_veto=[],times=times)
        for e in r['info']:
            if e['t'] in r['actor'] and e['transition'] and e['stats'] and not e['stats']['burst']:
                if not row['actor_veto'] or e['t']-row['actor_veto'][-1]>=5-1e-9:
                    row['actor_veto'].append(e['t'])
        for name,m in state['models'].items():
            values=score(z,m).tolist()
            row[name]=alarms(times,values,m['level'])
            row[name+'_scores']=values
        output.append(row)
    write_json(out/'results.json',output)
    write_csv(out/'summary.csv',summary(output))
    print((out/'summary.csv').read_text())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--objective',choices=['probability','crossing'],default='crossing')
    args=parser.parse_args()
    run(args.out,loss if args.objective=='probability' else crossing_loss)
