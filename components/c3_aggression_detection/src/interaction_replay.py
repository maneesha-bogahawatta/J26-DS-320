"""Test frozen UT interaction filters at real proposals on the existing C3 recordings."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from src import interaction_rank as rank, local_flow_trial as trial
from src.foundation_io import sha256,write_json,write_csv

view=rank.view
read=rank.read
ROOT=view.ROOT/'paired'


def streams():
    raw=read(view.det.sf.ROOT/'checks/results.json')['records']
    rise=read(trial.dual.OUT/'results.json')['records']['rise']
    ext=read(trial.extra.extra.OUT/'results.json')['records']
    result={}
    for name,rows in [('V1',raw['V1_all']),('actor',raw['change_motion']),('rise',rise)]:
        for r in rows:
            k=r['source']
            obj=result.setdefault(k,dict(row=r))
            if name in obj or any(obj['row'][f]!=r[f] for f in ('start_s','end_s','contact_s','fold')):
                raise ValueError('Unpaired data')
            obj[name]=r['warnings']
    for r in ext:
        k=r['source']
        if k in result:
            raise ValueError('Duplicate')
        result[k]=dict(row=dict(source=k,start_s=r['start'],end_s=r['end'],contact_s=None,
                           fold=0,frame_interval_s=0.),**{n:r[n] for n in ('V1','actor','rise')})
    for v in result.values():
        v['raw']=sorted(set(v['V1']+v['actor']))
        if not set(v['rise'])<=set(v['raw']):
            raise ValueError('Unknown proposal')
    if len(result)!=82 or len(ext)!=29:
        raise ValueError('Cohort changed')
    return result,{r['source'] for r in ext}


def pick(t,times,segments,offsets,boxes):
    j=np.searchsorted(times,t)
    if j>=len(times) or times[j]!=t:
        raise ValueError('Proposal clock mismatch')
    choices=[]
    for i in (j,j-1):
        if i<0 or segments[i]!=segments[j] or not 0<=t-times[i]<=.65:
            continue
        selected=view.people(boxes[offsets[i]:offsets[i+1]])
        if selected:
            choices.append((sum((b[3]-b[1])*b[4] for b in selected),int(i),selected))
    return max(choices)[1:] if choices else None


def frozen():
    for k,h in read(rank.ROOT/'frozen.json').items():
        if sha256(rank.ROOT/k)!=h:
            raise ValueError('Weight drift')
    p=read(rank.ROOT/'protocol.json')
    if p['code']!=sha256(rank.__file__) or p['plan']!=sha256(view.ROOT/'ut/plan.json'):
        raise ValueError('Training changed')
    return read(rank.ROOT/'weights.json')


def extraction():
    cv2.setNumThreads(1)
    frozen()
    data,extra=streams()
    inputs={r['key']:r for r in read(view.det.OUT/'sources.json')['sources']}
    ex=trial.extra.ROOT
    inputs.update({r['key']:r for r in read(trial.extra.extra.OUT/'protocol.json')['inputs']})
    train=set(read(view.ROOT/'ut/plan.json')['source'].values())
    ids={inputs[k]['digest'] for k in data}
    if ids&train or len(ids)!=82:
        raise ValueError('Train / evaluation overlap')
    hashes={d:read(d/'hashes.json') for d in (view.det.OUT,ex)}
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),heads=sha256(rank.ROOT/'frozen.json'),
         sources={k:dict(digest=inputs[k]['digest'],proposals=v['raw']) for k,v in data.items()}))
    embed=view.Embed()
    receipt={}
    for k,v in data.items():
        if not v['raw']:
            continue
        dest=ROOT/(k+'.npz')
        folder=ex if k in extra else view.det.OUT
        p=folder/(k+'.npz')
        r=inputs[k]
        if sha256(p)!=hashes[folder][k] or sha256(Path(r['video']))!=r['digest']:
            raise ValueError('Video or detection drift')
        if not dest.exists():
            with np.load(p,allow_pickle=False) as z:
                x,o,seg,times,idx=[z[n] for n in ('observed','offsets','segment','times','idx')]
                if not np.array_equal(times,r['times']) or not np.array_equal(view.det.sf.frame_numbers(times,z['fps']),idx):
                    raise ValueError('Frame alignment')
            selections={}
            for t in v['raw']:
                sel=pick(t,times,seg,o,x)
                if sel is not None:
                    i,b=sel
                    selections.setdefault(int(idx[i]),[]).append((t,i,b))
            meta,features=[],[]
            for n,im in view.frames(r['video'],selections):
                for t,i,b in selections[n]:
                    features.append(embed(im,b))
                    meta.append(dict(t=t,observation=float(times[i]),frame=n,people=len(b)))
            view.save(dest,meta,features)
        receipt[k]=sha256(dest)
    write_json(ROOT/'hashes.json',receipt)
    print('Proposal sources',len(receipt))


def evaluate():
    models=frozen()
    data,extra=streams()
    plan=read(ROOT/'plan.json')
    if plan['code']!=sha256(__file__) or plan['heads']!=sha256(rank.ROOT/'frozen.json'):
        raise ValueError('Replay changed')
    hashes=read(ROOT/'hashes.json')
    rows,detail={},[]
    for k,v in data.items():
        if plan['sources'][k]['proposals']!=v['raw']:
            raise ValueError('New proposals')
        scores={name:{} for name in models}
        if v['raw']:
            p=ROOT/(k+'.npz')
            if sha256(p)!=hashes[k]:
                raise ValueError('Feature drift')
            with np.load(p,allow_pickle=False) as z:
                meta=json.loads(str(z['meta']))
                x=z['x'].astype(float)
            for name,m in models.items():
                logits=rank.representation(x,name.split('_')[1])@m['beta']-m['level']
                for a,l in zip(meta,logits,strict=True):
                    if not 0<=a['t']-a['observation']<=.65 or not np.isfinite(l):
                        raise ValueError('Invalid evidence')
                    scores[name][a['t']]=float(l)
            for t in v['raw']:
                detail.append(dict(source=k,t=t,rise=t in v['rise'],**{n:s.get(t) for n,s in scores.items()}))
        for base in ('V1','rise','raw'):
            rows.setdefault(base,[]).append(trial.teacher_replay.replay_row(v['row'],[v[base]],lambda t:True))
            if base!='V1':
                for name,s in scores.items():
                    r=trial.teacher_replay.replay_row(v['row'],[v[base]],lambda t:s.get(t,0)>0)
                    rows.setdefault(base+'_'+name,[]).append(r)
    roster,base_folds=trial.base.dt.b.split_plan()
    folds=read(trial.ROOT/'protocol.json')['plan']
    if json.loads(json.dumps(base_folds))!=folds['folds']:
        raise ValueError('Source folds have changed')
    ref={r['source'] for r in rows['V1'] if trial.audit.outcome(r)=='timely'}
    results=[]
    for name,all_rows in rows.items():
        main=[r for r in all_rows if r['source'] not in extra]
        more=[r for r in all_rows if r['source'] in extra]
        check=trial.base.dt.audit(main,folds,roster)
        stats=trial.audit.first_stats(main,ref)
        if check['timely']!=stats['timely'] or abs(sum(r['end_s']-r['start_s'] for r in more)-1064)>1e-6:
            raise ValueError('Exposure or recount mismatch')
        n=sum(len(r['warnings']) for r in more)
        row=dict(name=name,**{k:stats[k] for k in ('timely','recall','premature','late','silent',
            'pre_window_alarms','false_alarms','per_hour')},extra=n,extra_per_hour=n*3600/1064,
            delay_200ms=stats['delay_hits']['200'])
        results.append(row)
        print(name,row['timely'],row['premature'],row['pre_window_alarms'],row['false_alarms'],n,row['delay_200ms'])
    write_json(ROOT/'results.json',dict(records=rows,extra=sorted(extra),summary=results))
    write_csv(ROOT/'comparison.csv',results)
    write_csv(ROOT/'proposals.csv',detail)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['extract','evaluate'])
    extraction() if p.parse_args().step=='extract' else evaluate()
