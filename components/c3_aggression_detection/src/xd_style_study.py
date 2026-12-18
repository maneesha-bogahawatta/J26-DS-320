"""Offline comparison with a matched ablation. No dashboard integration."""
from pathlib import Path
import argparse
import math
import torch
from torch import nn
from src.xd_transfer_study import raw, guard, BASE, SEEDS, OUT
from src.xd_comparison_audit import verify

BOOST = Path('outputs/xd_boost_20261217/comparison.json')


class StyleNet(nn.Module):
    def __init__(self, width, mix=True):
        super().__init__()
        self.mix = mix
        self.register_buffer('mean',torch.zeros(1,width,1))
        self.register_buffer('scale',torch.ones(1,width,1))
        self.backbone=nn.Sequential(nn.Conv1d(width,48,1), nn.GELU())
        self.head=nn.Sequential(nn.Conv1d(48,32,3),nn.GroupNorm(4,32),nn.GELU(),
                                nn.Dropout(.25),nn.Flatten(),nn.Linear(128,1))

    def forward(self,x):
        z=self.backbone(torch.asinh((x-self.mean)/self.scale))
        if self.training:
            perm=torch.randperm(len(z))
            amt=torch.rand(len(z),1,1)
            if self.mix:
                m=z.mean(-1,keepdim=True).detach()
                s=(z.var(-1,keepdim=True,correction=0)+1e-5).sqrt().detach()
                z=(z-m)/s*torch.lerp(s,s[perm],amt)+torch.lerp(m,m[perm],amt)
        return self.head(z).flatten()


def fit(out):
    plan=raw.read(BASE/'plan.json')
    guard(plan)
    out.mkdir(parents=True,exist_ok=False)
    fit_data,dev=[raw.load(plan['rows'],role) for role in ('fit','dev')]
    entries={}
    for name in ('plain','mixstyle'):
        nets=[raw.fit(fit_data,seed,factory=lambda w:StyleNet(w,name=='mixstyle'))[0] for seed in SEEDS]
        choice,_=raw.select(dev,raw.predict(nets,dev),max_alarms=1)
        path=out/(name+'.pt')
        with path.open('xb') as stream:
            torch.save([net.state_dict() for net in nets],stream)
        entries[name]=dict(sha=raw.sha256(path),development=choice)
        print(name,choice,flush=True)
    raw.write_json(out/'freeze.json',dict(models=entries,seeds=SEEDS,primary='mixstyle',
            fit=len(fit_data[0]),dev=len(dev[0]),plan=raw.sha256(BASE/'plan.json'),
            cohort=raw.sha256(OUT/'external.json'),reference=raw.sha256(BOOST)))


def load_test():
    rows=raw.read(OUT/'external.json')
    if len(rows)!=139 or len({r['group'] for r in rows})!=139:
        raise ValueError('Roster changed')
    try:
        raw.ROOT=OUT
        test=raw.load(rows,'eval')
    finally:
        raw.ROOT=BASE
    for label in test[1].values():
        label['kind']='xd_segment_proxy'
    return test,{r['key']:r for r in rows}


def matched(rows):
    controls=[r for r in rows if r['proxy_time_s'] is None and r['end_s']>=16]
    counts=[sum(t<16 for t in r['warnings']) for r in controls]
    return dict(clips=len(counts),affected=sum(c>0 for c in counts),alarms=sum(counts),
                per_hour=sum(counts)*3600/(16*len(counts)))


def run(out):
    fit(out)
    frozen=raw.read(out/'freeze.json')
    for key,path in [('cohort',OUT/'external.json'),('plan',BASE/'plan.json'),('reference',BOOST)]:
        if raw.sha256(path)!=frozen[key]:
            raise ValueError('Manifest mismatch')
    data,roster=load_test()
    old=raw.read(BOOST)['records']
    results={'LightGBM':dict(check=verify(old,roster),prefix=matched(old))}
    for name,entry in frozen['models'].items():
        path=out/(name+'.pt')
        if raw.sha256(path)!=entry['sha']:
            raise ValueError('Changed weights')
        nets=[]
        for state in torch.load(path,weights_only=True,map_location='cpu'):
            net=StyleNet(state['mean'].shape[1],name=='mixstyle')
            net.load_state_dict(state)
            nets.append(net.eval())
        stats,rows=raw.evaluate(data,raw.predict(nets,data),entry['development']['level'])
        for row in rows:
            row['proxy_time_s']=row.pop('contact_s')
        check=verify(rows,roster)
        if any(not math.isclose(check[k],stats[k]) for k in ('timely','events','per_hour','false_alarms','control_seconds')):
            raise ValueError('Count mismatch')
        results[name]=dict(check=check,prefix=matched(rows),records=rows,summary=stats)
        print(name,stats,check,flush=True)
    raw.write_json(out/'results.json',dict(models=results,verified_contact=False,previously_seen=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('outputs/xd_style_20261217'))
    torch.set_num_threads(2)
    run(parser.parse_args().out)
