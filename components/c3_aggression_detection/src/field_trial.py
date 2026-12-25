"""Compare full and center-only interaction fields at identical causal decision times."""
import torch
import numpy as np
from src import field_cache as fc
from src.foundation_io import sha256,write_json,write_csv

d=fc.d
ROOT=fc.ROOT/'trial'
MODES=('full','center')


def interaction(x):
    """Opposing local velocities, with support in both image regions."""
    # x is (time, rows, columns, xy), in resized pixels per second.
    if x.ndim!=4 or x.shape[-1]!=2 or not torch.isfinite(x).all():
        raise ValueError('Invalid field')
    v=x.clamp(-128,128)
    mag=v.norm(dim=-1)
    moving=((mag-5)/15).clamp(0,1)
    active=(moving*v.norm(dim=-1)).mean((1,2))
    coherence=(moving[...,None]*v).mean((1,2)).norm(dim=1)
    toward=[]
    apart=[]
    for j,axis in enumerate((2,1)):
        for gap in (3,7,12):
            a=v.narrow(axis,0,v.shape[axis]-gap)
            b=v.narrow(axis,gap,v.shape[axis]-gap)
            # Shared translation contributes nothing. Require both sides to move.
            close=torch.minimum(a[...,j],-b[...,j]).clamp_min(0)
            far=torch.minimum(-a[...,j],b[...,j]).clamp_min(0)
            lateral=(a[...,1-j]-b[...,1-j]).abs()
            for z,acc in ((close,toward),(far,apart)):
                strength=(z-5-.25*lateral).clamp_min(0)
                acc.append(strength.flatten(1).topk(4,dim=1).values.mean(1))
    peak=lambda arr: torch.stack(arr,1).amax(1)
    return torch.log1p(torch.stack([peak(toward),peak(apart),active,
                         (active-coherence).clamp_min(0),moving.mean((1,2))*100],1))


def descriptors(fields,valid,segment,mode):
    if mode not in MODES:
        raise ValueError(mode)
    x=fields if mode=='full' else fields[:,:,7:25]
    f=interaction(x).double()
    prev=torch.zeros_like(f)
    count=torch.zeros(len(f),dtype=f.dtype)
    for lag in range(1,9):
        ok=valid[:-lag] & (segment[lag:]==segment[:-lag])
        prev[lag:]+=f[:-lag]*ok[:,None]
        count[lag:]+=ok
    delta=f-prev/count.clamp_min(1)[:,None]
    return torch.cat((f,delta),1),valid & (count>=1)


def load():
    sources=fc.sources()
    checks=d.read(fc.ROOT/'hashes.json')
    features={m:{} for m in MODES}
    labels={}
    for k,r in sources.items():
        p=fc.ROOT/(k+'.npz')
        if sha256(p)!=checks[k]:
            raise ValueError(k)
        with np.load(p,allow_pickle=False) as z:
            if str(z['digest'])!=r['digest'] or not np.array_equal(z['idx'],d.extra.sf.frame_numbers(r['times'],float(z['fps']))):
                raise ValueError('Feature mismatch')
            v,valid,seg=[torch.from_numpy(z[a]) for a in ('v','valid','segment')]
        times=torch.tensor(r['times'],dtype=torch.double)
        for m in MODES:
            x,keep=descriptors(v,valid,seg,m)
            features[m][k]=x[keep]
            labels[k]=(times[keep],r.get('label',{}).get('contact_s'))
    return features,labels


def run():
    torch.set_num_threads(1)
    ref=d.OUT/'crossing/results.json'
    write_json(ROOT/'plan.json',dict(script=sha256(__file__),flow=sha256(fc.ROOT/'plan.json'),
         fit=sha256(d.__file__),roster=sha256(ref),models=MODES,primary='full',delivery_delay=.2))
    bank,labels=load()
    rows=d.read(ref)
    output=[]
    for i in range(5):
        frozen=torch.load(d.OUT/'crossing'/f'fold{i}.pt',weights_only=True)
        train,dev=frozen['train'],frozen['dev']
        # No invalid optical flow is interpreted as observed stillness.
        usable=[]
        for k in train:
            t,c=labels[k]
            if len(t) and (c is None or d.masks(t,c,d.MODES['delayed'])[1].any(1).all()):
                usable.append(k)
        state=dict(train=usable,excluded=sorted(set(train)-set(usable)),dev=dev,models={})
        for mode in MODES:
            data=bank[mode]
            model=d.fit(data,labels,usable,d.MODES['delayed'],d.crossing_loss)
            model['level']=max(d.score(data[k],model).max().item() for k in dev
                               if labels[k][1] is None and len(data[k]))
            state['models'][mode]=model
        path=ROOT/f'fold{i}.pt'
        if not path.exists():
            torch.save(state,path)
        frozen=torch.load(path,weights_only=True)
        for mode,m in state['models'].items():
            if any(not torch.equal(torch.as_tensor(v),torch.as_tensor(frozen['models'][mode][j]))
                   for j,v in m.items()):
                raise ValueError('Model drift')
        for r in rows:
            if r['fold']!=i:
                continue
            k=r['key']
            t,c=labels[k]
            if k in train+dev or c!=r['contact']:
                raise ValueError('Overlap or wrong reference')
            entry={a:r[a] for a in ('key','fold','seconds','cohort','contact','V1','veto','actor_veto')}
            entry.update(times=t.tolist(),total=len(r['times']))
            for mode,m in state['models'].items():
                vals=d.score(bank[mode][k],m).tolist()
                entry[mode]=d.alarms(t.tolist(),vals,m['level'])
                entry[mode+'_scores']=vals
            output.append(entry)
    write_json(ROOT/'records.json',output)
    # Reuse the existing paired evaluator, explicitly remap its two variant names.
    table=d.summary([dict(**r,zero=r['center'],delayed=r['full']) for r in output])
    for row in table:
        row['method']={'zero':'center','delayed':'full'}.get(row['method'],row['method'])
    write_csv(ROOT/'summary.csv',table)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
