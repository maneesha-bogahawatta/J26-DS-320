"""Explore a source-deletion guard without changing the archived model."""
from pathlib import Path
import torch
from src import reference_guard as g, delivery_train as d, crowd_confirmation as cc
from src.foundation_io import sha256,write_json,write_csv

OUT=Path('outputs/reference_guard_20261225')
RESCUE=Path('outputs/rgb_rescue_20261225/gate.json')


def run():
    torch.set_num_threads(1)
    ref=cc.fusion.ROOT/'events.json'
    plan=dict(code=sha256(__file__),guard=sha256(g.__file__),replay=sha256(ref),inputs=sha256(RESCUE),
              primary='guard',alternative='guard_plus_rgb',delay='one sample',posthoc=True)
    write_json(OUT/'plan.json',plan)
    _,splits,_,cache,_,_=d.dt.prepare()
    bank=d.backgrounds()
    for k,(ctx,_,x,_) in cache.items():
        bank[k]=(x,[a['t_s'] for a in ctx['records']])
    signals={r['key']:r for r in d.read(ref)}
    base={r['key']:r for r in d.read(cc.ROOT/'results.json')}
    rows=[]
    audit=[]
    for r in d.read(RESCUE)['events']:
        k=r['key']
        rec=signals[k]
        fold=rec['fold']
        train,dev,held=d.dt.partitions(splits,fold)
        if k in train+dev or (k in cache and k not in held) or base[k]['crowd']!=r['base']:
            raise ValueError('Split or baseline drift')
        ck=cc.fusion.actor.mc.DEST/f'fold{fold}.pt'
        state=torch.load(ck,map_location='cpu',weights_only=True)
        refs=state['refs']
        if refs['train']!=train or state['dev']!=dev or len(refs['positive'])+len(refs['negative'])!=len(train):
            raise ValueError('Reference mismatch')
        guard=g.Guard(refs)
        x,times=bank[k]
        if not set(r['base']+r['contrast'])<=set(times):
            raise ValueError('Missing proposal tick')
        approved=[]
        combined=[]
        for feat,t,obs in zip(x,times,rec['signals'],strict=True):
            raw,bound,alert=guard.step(t,obs[1],feat,obs[3],t in r['base'])
            if obs[0]!=t or abs(raw-obs[4])>1e-6:
                raise ValueError('Retrieval drift '+k)
            if alert:
                approved.append(t)
            if (alert or t in r['contrast']) and (not combined or t-combined[-1]>=5-1e-9):
                combined.append(t)
            if alert or t in r['base'] or t in r['contrast']:
                audit.append(dict(key=k,t=t,margin=raw,minimum=bound,proposal=t in r['base'],guard=alert,rgb=t in r['contrast']))
        rows.append(dict(key=k,fold=fold,seconds=r['seconds'],contact=r['contact'],base=r['base'],guard=approved,guard_plus_rgb=combined))
    pos=[r for r in rows if r['contact'] is not None]
    neg=[r for r in rows if r['contact'] is None]
    if (len(pos),len(neg),len({r['key'] for r in rows}))!=(26,68,94):
        raise ValueError('Invalid roster')
    table=[]
    for m in ['base','guard','guard_plus_rgb']:
        lead=[r['contact']-r[m][0] for r in pos if r[m]]
        n=sum(len(r[m]) for r in neg)
        table.append(dict(policy=m,hits=sum(1<=x<=3 for x in lead),adjusted=sum(1.2<=x<=3.2 for x in lead),
                         early=sum(x>3 for x in lead),late=sum(x<1 for x in lead),silent=len(pos)-len(lead),
                         alarms=n,rate=n*3600/sum(r['seconds'] for r in neg)))
    write_json(OUT/'events.json',rows)
    write_csv(OUT/'audit.csv',audit)
    write_csv(OUT/'summary.csv',table)
    print((OUT/'summary.csv').read_text())


if __name__=='__main__':
    run()
