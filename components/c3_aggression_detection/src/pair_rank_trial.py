"""Fold-separated experiment with latent pair ranking and a frozen negative ceiling."""
import numpy as np
import torch
from src import pair_rank as pr,restart_pose as rp,dyad_replay as dr,crowd_confirmation as cc
from src.bout_union import union
from src.foundation_io import write_json,write_csv,sha256

read=rp.read
ROOT=rp.ROOT.parent/'ranking'


def streams():
    files=[rp.det.OUT,dr.OLD.extra.ROOT,rp.ROOT]
    roles={r['key']:r['role'] for r in read(rp.det.OUT/'sources.json')['sources']}
    data={}
    digests={}
    for directory in files:
        for k,checksum in read(directory/'hashes.json').items():
            if roles.get(k) in ('proxy','walk'):
                continue
            path=directory/(k+'.npz')
            if sha256(path)!=checksum:
                raise ValueError('Detector bank changed')
            with np.load(path,allow_pickle=False) as z:
                if str(z['weights'])!=rp.det.SHA:
                    raise ValueError('Pose version')
                digest=str(z['digest'])
                if digest in digests and digests[digest]!=k:
                    raise ValueError('Duplicated source')
                digests[digest]=k
                if k in data:
                    if directory!=rp.ROOT or not k.startswith('pos_'):
                        raise ValueError('Unexpected override')
                    if not np.allclose(z['times'][:len(data[k])],[v[0] for v in data[k]]):
                        raise ValueError('Timing drift')
                data[k]=pr.sequence(z)
    return data,roles


def first_hits(rows,method):
    positives=[r for r in rows if r['contact'] is not None]
    negative=[r for r in rows if r['contact'] is None]
    if (len(positives),len(negative))!=(26,68):
        raise ValueError('Roster drift')
    leads=[r['contact']-r[method][0] for r in positives if r[method]]
    alarms=sum(len(r[method]) for r in negative)
    return dict(method=method,frame=sum(1<=l<=3 for l in leads),delay200=sum(1.2<=l<=3.2 for l in leads),
        early=sum(l>3.2 for l in leads),late=sum(l<1.2 for l in leads),silent=26-len(leads),
        alarms=alarms,rate=alarms*3600/sum(r['seconds'] for r in negative))


def main():
    torch.set_num_threads(1)
    path=rp.rc.ROOT/'plan.json'
    fold_file=rp.fc.d.OUT/'crossing/plan.json'
    labels={x['key']:x for x in read(path)['rows']}
    folds=read(fold_file)['folds']
    old={x['key']:x for x in read(cc.ROOT/'results.json')}
    rows=[r for r in read(rp.rc.v1.ref.u.ROOT/'results.json') if r['cohort']!='actor_only']
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),model=sha256(pr.__file__),
               labels=sha256(path),folds=sha256(fold_file),posthoc=True,primary='ranking',
               secondary='combined',calibration='max development negative',delay=.2))
    data,roles=streams()
    episodes={r['key']:[(0.,r['contact'])] for r in rows if r['contact'] is not None}
    for k,r in labels.items():
        episodes.setdefault(k,[]).extend((z['clear'],z['contact']) for z in r['episodes'])
    tests=[]
    restarts=[]
    coverage=[]
    for i,(train,dev,held,_) in enumerate(folds):
        fit=train+[k for k,v in roles.items() if v=='train']
        validation=dev+[k for k,v in roles.items() if v=='dev']
        eval_rows=[r for r in rows if r['fold']==i]
        repeat=[k for k,v in labels.items() if v['fold']==i]
        evaluation={r['key'] for r in eval_rows}|set(repeat)
        if (set(fit)&set(validation) or set(fit+validation)&evaluation or
                set(held)!={r['key'] for r in eval_rows if r['contact'] is not None}):
            raise ValueError('Fold overlap')
        positive={k:pr.grouped(data[k],episodes[k]) for k in fit if k in episodes}
        normal={k:pr.bag(data[k],0.,np.inf) for k in fit if k not in episodes}
        m=pr.train(positive,normal)
        dev_scores=[pr.score(m,v) for k in validation if k not in episodes for t,v in data[k] if len(v)]
        if not dev_scores:
            raise ValueError('No calibration pairs')
        m.update(level=max(dev_scores),train=fit,dev=validation,dev_ticks=len(dev_scores))
        write_json(ROOT/f'fold{i}.json',m)
        print(i,len(m['used']),sum(m['used'].values()),len(m['normal']),len(dev_scores),flush=True)
        for r in eval_rows:
            k=r['key']
            seq=[(t,x) for t,x in data[k] if r['contact'] is None or t<r['contact']]
            alarms=pr.alarms(seq,m)
            crowd=old[k]['crowd']
            tests.append(dict(key=k,contact=r['contact'],seconds=r['seconds'],fold=i,
                         ranking=alarms,crowd=crowd,V1=r['V1'],combined=union(alarms,crowd)))
        for k in repeat:
            alarms=pr.alarms(data[k],m)
            for z in labels[k]['episodes']:
                alert=next((t for t in alarms if z['clear']<=t<z['contact']),None)
                restarts.append(dict(key=k,fold=i,frame=alert,**z,
                        status=rp.rc.v1.ref.classify(z['contact'],None if alert is None else alert+.2)))
        for k in sorted(set(held)|set(repeat)):
            for start,c in episodes[k]:
                target=[x for t,x in data[k] if start<=t and 1.2<=c-t<=3.2]
                coverage.append(dict(key=k,first=start==0,contact=c,ticks=len(target),
                    available=sum(len(x)>0 for x in target),pairs=sum(len(x) for x in target)))
    if len(restarts)!=15 or len(coverage)!=41:
        raise ValueError('Restart count')
    table=[first_hits(tests,name) for name in ('V1','crowd','ranking','combined')]
    write_json(ROOT/'events.json',tests)
    write_csv(ROOT/'coverage.csv',coverage)
    write_csv(ROOT/'restarts.csv',restarts)
    write_csv(ROOT/'summary.csv',table)
    print(table)
    print('restart hits',sum(r['status']=='timely' for r in restarts))


if __name__=='__main__':
    main()
