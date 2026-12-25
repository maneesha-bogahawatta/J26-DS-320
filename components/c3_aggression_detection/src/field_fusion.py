"""Frozen CLIP / full-width motion fusion with a strict causal decision clock."""
from pathlib import Path
import numpy as np
import torch
from src import field_trial as trial, actor_monitor as actor
from src.foundation_io import sha256,write_csv,write_json

d=trial.d
ROOT=trial.fc.ROOT/'fusion'
MODES=('joint','instant','field_confirmed')


def joint_score(motion,appearance,config):
    return min((motion-config['mu_m'])/config['sd_m'],
               (appearance-config['mu_a'])/config['sd_a'])


class Fusion:
    def __init__(self,config):
        self.config=config
        self.last={key:-np.inf for key in MODES}
        self.clock=None
        self.segment=None
        self.previous=None

    def step(self,t,segment,field,clip,margin):
        if not np.isfinite([t,clip,margin]).all() or (field is not None and not np.isfinite(field)):
            raise ValueError('Nonfinite')
        if self.clock is not None and t<=self.clock:
            raise ValueError('Nonmonotonic timestamp')
        if self.segment!=segment or self.clock is None or t-self.clock>.5:
            self.previous=None
        self.segment,self.clock=segment,t
        motion=field
        if self.previous is not None and field is not None:
            motion=max(self.previous,field)
        self.previous=field
        if field is None or margin<=0 or clip<=.5:
            return []
        c=self.config
        flags={'joint':joint_score(motion,clip,c)>c['joint'],
               'instant':joint_score(field,clip,c)>c['instant'],
               'field_confirmed':field>c['field_level']}
        alarms=[]
        for key,above in flags.items():
            if above and t-self.last[key]>=5.-1e-9:
                self.last[key]=t
                alarms.append(key)
        return alarms


def calibrate(negative,level):
    # Both sensors must exceed their own typical values even on a quiet development set.
    pairs=[]
    for rows in negative:
        last=None
        for t,seg,m,a,margin in rows:
            if m is not None:
                recent=m if last is None or last[1]!=seg or t-last[0]>.5 else max(m,last[2])
                pairs.append((m,a,margin,recent))
            last=None if m is None else (t,seg,m)
    values=np.asarray(pairs)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Empty calibration')
    config=dict(field_level=float(level))
    for j,name in enumerate(('m','a')):
        config['mu_'+name]=float(values[:,j].mean())
        config['sd_'+name]=max(float(values[:,j].std()),1e-8)
    for key,col in [('joint',3),('instant',0)]:
        config[key]=max([0.]+[joint_score(float(p[col]),float(p[1]),config)
                              for p in pairs if p[2]>0 and p[1]>.5])
    return config


def load_extra():
    folder=d.OUT/'controls80'
    hashes={r['key']:r['features'] for r in d.read(folder/'result.json')['rows']}
    for r in d.read(folder/'plan.json')['rows']:
        k=r['video_id']
        p=folder/(k+'.npz')
        if sha256(p)!=hashes[k]:
            raise ValueError('Control features changed')
        with np.load(p,allow_pickle=False) as z, np.load(trial.fc.ROOT/'additional'/(k+'.npz'),allow_pickle=False) as f:
            if not np.array_equal(z['idx'],f['idx']) or str(f['digest'])!=r['content_sha256']:
                raise ValueError(k)
            yield k,torch.from_numpy(z['x']),(z['idx']/z['fps']).tolist(),r['duration']


def signals(k,features,times,state,head,extra=False):
    p=(trial.fc.ROOT/'additional' if extra else trial.fc.ROOT)/(k+'.npz')
    with np.load(p,allow_pickle=False) as z:
        if not np.array_equal(trial.fc.d.extra.sf.frame_numbers(times,float(z['fps'])),z['idx']):
            raise ValueError('Frame disagreement '+k)
        v,valid,segment=[torch.from_numpy(z[a]) for a in ('v','valid','segment')]
    x,ok=trial.descriptors(v,valid,segment,'full')
    vals=d.score(x,head).tolist()
    monitor=actor.Monitor(state)
    rows=[]
    for t,seg,vec,m,keep in zip(times,segment.tolist(),features,vals,ok.tolist(),strict=True):
        clip=monitor.update(t,vec,seg)
        rows.append((t,seg,m if keep else None,clip['smoothed'],clip['motion_margin']))
    return rows


def run():
    torch.set_num_threads(1)
    ref=trial.ROOT/'records.json'
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),reference=sha256(ref),
               primary='joint',delay=.2,alternatives=MODES[1:],frozen=True,
               threshold='peak on dev negatives',locked_test=False,exploratory=True))
    _,plan,_,cache,_,_=d.dt.prepare()
    checks=d.read(trial.fc.ROOT/'hashes.json')
    for k,h in checks.items():
        if sha256(trial.fc.ROOT/(k+'.npz'))!=h:
            raise ValueError('Flow drift')
    bank=d.backgrounds()
    for k,(c,_,x,_) in cache.items():
        bank[k]=(x,[v['t_s'] for v in c['records']])
    records=d.read(ref)
    for k,x,times,duration in load_extra():
        if k in bank:
            raise ValueError('Repeated clip')
        bank[k]=(x,times)
        records.append(dict(key=k,fold=0,cohort='controls80',seconds=duration,contact=None))
    result=[]
    for fold in range(5):
        flow=trial.ROOT/f'fold{fold}.pt'
        clip=actor.mc.DEST/f'fold{fold}.pt'
        f,s=[torch.load(p,weights_only=True,map_location='cpu') for p in (flow,clip)]
        train,dev,held=d.dt.partitions(plan,fold)
        if train!=s['refs']['train'] or train!=f['train'] or dev!=s['dev'] or dev!=f['dev']:
            raise ValueError('Split mismatch')
        head=f['models']['full']
        controls=[k for k in dev if cache[k][3]['contact_s'] is None]
        config=calibrate([signals(k,*bank[k],s,head) for k in controls],head['level'])
        write_json(ROOT/f'fold{fold}.json',dict(head=config,field=sha256(flow),actor=sha256(clip),controls=controls))
        for r in records:
            if r['fold']!=fold:
                continue
            k=r['key']
            if k in train+dev or (k in cache and k not in held):
                raise ValueError('Fit overlap')
            rows=signals(k,*bank[k],s,head,extra=r['cohort']=='controls80')
            if 'full_scores' in r and not np.allclose([v[2] for v in rows if v[2] is not None],r['full_scores'],atol=1e-8):
                raise ValueError('Field replay mismatch')
            gate=Fusion(config)
            item={key:r[key] for key in ('key','cohort','contact','seconds','fold')}
            item.update({name:[] for name in MODES})
            for values in rows:
                for name in gate.step(*values):
                    item[name].append(values[0])
            item['signals']=rows
            result.append(item)
    if len({r['key'] for r in result})!=116:
        raise ValueError('Missing recording')
    write_json(ROOT/'events.json',result)
    bykey={r['key']:r for r in records}
    pos=[r for r in result if r['cohort']=='fight']
    neg=[r for r in result if r['cohort'] in ('main','extra','fresh')]
    assert len(pos)==26 and len(neg)==68
    table=[]
    for name in ('V1','veto','actor_veto','full')+MODES:
        times=lambda r:r[name] if name in MODES else bykey[r['key']][name]
        leads=[r['contact']-times(r)[0] for r in pos if times(r)]
        alarms=sum(len(times(r)) for r in neg)
        more=sum(len(times(r)) for r in result if r['cohort']=='controls80') if name in MODES else None
        table.append(dict(method=name,nominal=sum(1<=x<=3 for x in leads),
                     hits200=sum(1.2<=x<=3.2 for x in leads),premature=sum(x>3.2 for x in leads),
                     late=sum(x<1.2 for x in leads),silent=26-len(leads),alarms=alarms,
                     rate=alarms*3600/sum(r['seconds'] for r in neg),
                     additional19=sum(len(times(r)) for r in result if r['cohort']=='actor_only')
                         if name not in ('V1','veto') else None,additional3=more))
    write_csv(ROOT/'summary.csv',table)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
