"""Distil a visual direction using publisher regions from fitting sources only."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from src import direction_trial as dt, actor_teacher as teacher
from src.direction_trial import raw, ROOT, sha256, write_json, it, sp

DEST = ROOT/'student'
MODES = ('actor','placebo','contrast','change')


def direction(views):
    """A recording contributes one vote regardless of duration or visible box count."""
    x = F.normalize(views,dim=-1)
    diff = x[:,:1] - x[:,1:]
    return F.normalize(diff.mean(0),dim=-1)


def learn(keys, cache):
    refs = raw.read(teacher.OUT/'receipt.json')['sources']
    used, axes = [], []
    for k in keys:
        if cache[k][3]['contact_s'] is None:
            continue
        path = teacher.OUT/(k+'.npz')
        if sha256(path) != refs[k]['sha']:
            raise ValueError('Teacher mismatch')
        if not refs[k]['n']:
            continue
        with np.load(path,allow_pickle=False) as a:
            x = torch.from_numpy(a['x']).double()
            if x.shape != (refs[k]['n'],3,512) or not torch.isfinite(x).all():
                raise ValueError('Bad teacher')
            axes.append(direction(x))
            used.append(k)
    if len(used)<5:
        raise ValueError('Insufficient references')
    actor, placebo = torch.stack(axes).mean(0)
    return used, dict(actor=F.normalize(actor,dim=0),placebo=F.normalize(placebo,dim=0),
                      contrast=F.normalize(actor-placebo,dim=0))


def project(x, axis, change):
    z = F.normalize(x) @ axis
    if change:
        # Compare to an expanding history capped at 5 seconds. No clock input.
        t = torch.arange(len(z))
        accum = torch.cat([z.new_zeros(1),z.cumsum(0)])
        z = z - (accum[t]-accum[(t-12).clamp_min(0)]) / t.clamp(1,12)
        z[0] = 0.
    return (8*z).sigmoid().tolist()


def predict(cache, keys, m):
    if set(m['train']) & set(keys):
        raise ValueError('Teacher leakage')
    scores = [project(cache[k][2],m['axis'],m['change']) for k in keys]
    return ([cache[k][0] for k in keys],{k:cache[k][3] for k in keys}),scores


def run(out):
    roster,plan,video,cache,_,_ = dt.prepare()
    out.mkdir(exist_ok=False,parents=True)
    write_json(out/'protocol.json',dict(plan=plan,script=sha256(Path(__file__)),modes=MODES,
               teacher=sha256(teacher.OUT/'receipt.json'),exploratory=True,new_manual_labels=False))
    for i in range(5):
        fit,dev,_ = dt.partitions(plan,i)
        used,axes = learn(fit,cache)
        for name in MODES:
            m = dict(train=fit,used=used,axis=axes['contrast' if name=='change' else name],
                     change=name=='change')
            m['level'],m['dev'] = sp.calibrate(*predict(cache,dev,m))
            torch.save(m,out/f'{name}{i}.pt')
        print('fit',i,len(used),flush=True)
    records = {name:[] for name in MODES}
    for i in range(5):
        fit,dev,test = dt.partitions(plan,i)
        for name in MODES:
            m = torch.load(out/f'{name}{i}.pt',map_location='cpu',weights_only=True)
            if m['train']!=fit or set(m['used'])-set(fit):
                raise ValueError('Partition changed')
            _,rr = raw.evaluate(*predict(cache,test,m),m['level'])
            records[name].extend(dict(r,fold=i) for r in rr)
    stats = {name:dt.audit(rr,plan,roster) for name,rr in records.items()}
    write_json(out/'comparison.json',dict(summary=stats,records=records))
    for k,s in stats.items():
        print(k,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],s['pre_window_alarms'])


if __name__=='__main__':
    torch.set_num_threads(3)
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEST)
    run(p.parse_args().out)
