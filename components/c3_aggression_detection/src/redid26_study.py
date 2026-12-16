"""Offline, grouped CPU experiment on publisher-timed recordings."""
import argparse
from pathlib import Path
import torch
from torch import nn
from src.redid26_inputs import ROOT, SOURCE, raw
from src import crossfit_cpu as study

SEEDS=(103,211,307)
D1,D2='dancing_001_small','dancing_002_small'


class ResidualNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,width,1))
        self.register_buffer('scale',torch.ones(1,width,1))
        self.entry=nn.Conv1d(width,32,1)
        self.block=nn.Sequential(nn.GroupNorm(4,32),nn.GELU(),nn.Conv1d(32,32,3,padding=1),
                                 nn.Dropout(.3),nn.GELU(),nn.Conv1d(32,32,3,padding=1))
        self.out=nn.Sequential(nn.LayerNorm(64),nn.Dropout(.3),nn.Linear(64,1))

    def forward(self,x):
        z=self.entry(torch.asinh((x-self.mean)/self.scale))
        h=z+self.block(z)
        return self.out(torch.cat([h.mean(-1),h.amax(-1)],1)).flatten()


def partitions(rows):
    ids=lambda group:sorted([r['key'] for r in rows if r['group']==group],key=study.p.order)
    folds=[ids('replay')]+[ids('fit')[i::4]+ids('development')[i:i+1] for i in range(4)]
    if list(map(len,folds))!=[6,5,5,5,5] or len(set(sum(folds,[])))!=26:
        raise ValueError('Invalid grouping')
    controls=sorted(set(ids('dance')+ids('avenue'))-{D1,D2})
    if len(controls)!=18:
        raise ValueError('Missing controls')
    for i,held in enumerate(folds):
        pool=sorted(set(sum(folds,[]))-set(held),key=study.p.order)
        dev=ids('development') if i==0 else pool[:4]
        fit=sorted(set(pool)-set(dev))+[D1]
        dev=dev+[D2]
        if set(fit)&set(dev) or set(fit+dev)&set(held+controls):
            raise ValueError('Split overlap')
        yield fit,dev,held,controls


def subset(data,keys):
    c,l,x,y=data
    return [c[k] for k in keys],{k:l[k] for k in keys},{k:x[k] for k in keys},{k:y[k] for k in keys}


def load(rows):
    original=raw.ROOT
    try:
        raw.ROOT=ROOT
        c,l,x,y=raw.load(rows,'fit')
    finally:
        raw.ROOT=original
    contexts={v['video_id']:v for v in c}
    for r in rows:
        k=r['key']
        if contexts[k]['records'][-1]['t_s']>=r['end']:
            raise ValueError('Outside period')
        l[k].update(kind='redid_first_contact' if r['onset'] is not None else r['group'],
                    frame_interval_s=1/r['fps'])
    return contexts,l,x,y


def reference(roster,keys):
    model,state=study.previous.load_model(study.data.V1)
    if set(keys)&(set(state['fit_ids'])|set(state['dev_ids'])):
        raise ValueError('V1 overlap')
    records=[]
    for name in ('whole_recording_pilot_v1','whole_recording_expanded_v1','redid_dancing_screen_v1','avenue_controls_20261216'):
        contexts,d,e=study.bundle(study.OUT/name)
        cs=[c for c in contexts if c['video_id'] in keys]
        labels={}
        for c in cs:
            k=c['video_id']
            r=roster[k]
            if c['start']!=0 or c['end']<r['end']-1e-5 or c.get('source_sha256',r['digest'])!=r['digest']:
                raise ValueError(k)
            labels[k]=dict(contact_s=r['onset'],frame_interval_s=1/r['fps'],kind=r['group'])
        scores=study.p.forecasts(cs,model,d,e,feature_loader=lambda c,d,r:study.p.features_for(c,d,r,pose=False))
        truncated=[]
        for j,c in enumerate(cs):
            end=roster[c['video_id']]['end']
            n=sum(v['t_s']<end for v in c['records'])
            truncated.append(dict(c,records=c['records'][:n],end=end))
            scores[j]=scores[j][:n]
        result,_=raw.replay(truncated,scores,labels,state['threshold'],scene_identity=True,
                            policy_config=state.get('trial_config'))
        records.extend(result['sources'])
    if sorted(keys)!=sorted(r['source'] for r in records):
        raise ValueError('V1 cohort mismatch')
    return records


def train(data,keys,path):
    nets=[raw.fit(subset(data,keys),seed,factory=ResidualNet)[0] for seed in SEEDS]
    with path.open('xb') as f:
        torch.save([net.state_dict() for net in nets],f)
    restored=[]
    for weights in torch.load(path,map_location='cpu',weights_only=True):
        m=ResidualNet(weights['mean'].shape[1])
        m.load_state_dict(weights)
        restored.append(m.eval())
    return restored


def run(out):
    rows=raw.read(ROOT/'roster.json')
    out.mkdir(parents=True,exist_ok=False)
    roster={r['key']:r for r in rows}
    audit=raw.read(SOURCE)['records']
    for k,a in audit.items():
        if a['full_history'] and (a['first_s']!=roster[k]['onset'] or a['sha256']!=roster[k]['digest']):
            raise ValueError('Audit mismatch')
    splits=list(partitions(rows))
    raw.write_json(out/'plan.json',dict(splits=splits,seeds=SEEDS,source=raw.sha256(SOURCE)))
    data=load(rows)
    ref=reference(roster,splits[0][2]+splits[0][3])
    print('V1',raw.summarize(ref),flush=True)
    raw.write_json(out/'v1.json',ref)
    oof=[]
    for i,(fit,dev,held,controls) in enumerate(splits):
        nets=train(data,fit,out/f'fold{i}.pt')
        development=subset(data,dev)
        best,_=raw.select(development,raw.predict(nets,development),max_alarms=0)
        raw.write_json(out/f'dev{i}.json',best)
        test=subset(data,held+(controls if i==0 else []))
        results,_=raw.replay(test[0],raw.predict(nets,test),test[1],best['level'],scene_identity=True)
        recs=results['sources']
        if i==0:
            paired=recs
            if sorted((r['source'],r['end_s'],r['contact_s']) for r in ref)!=sorted((r['source'],r['end_s'],r['contact_s']) for r in paired):
                raise ValueError('Timing mismatch')
            print('New',raw.summarize(paired),flush=True)
        oof.extend(dict(r,fold=i) for r in recs if r['contact_s'] is not None)
        print('Fold',i,len(oof),flush=True)
    if len(oof)!=26 or len({r['source'] for r in oof})!=26:
        raise ValueError('Invalid OOF')
    hits=sum(bool(r['warnings']) and 1-1e-8<=r['contact_s']-r['warnings'][0]<=3+1e-8 for r in oof)
    final_keys=sorted(r['key'] for r in rows if r['group'] not in ('avenue','dance'))+[D1,D2]
    train(data,final_keys,out/'all26_research.pt')
    report=dict(V1=raw.summarize(ref),candidate=raw.summarize(paired),
                oof=dict(events=len(oof),timely=hits,recall=hits/len(oof)),full_fit=final_keys,
                final_model_evaluated=False,paired_records=paired,held_out=oof)
    raw.write_json(out/'results.json',report)
    print(report['oof'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'study')
    torch.set_num_threads(2)
    run(p.parse_args().out)
