"""Offline data ablation. The original random forest implementation is unchanged."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from src import raw_forest_trial as rf
from src.raw_trial_inputs import order

raw=rf.raw
ARMS=('original','grouped','stable','combined')


def thin(times,valid):
    """Keep disjoint raw frame spans in a training recording."""
    result=[]
    for i in valid:
        if not result or i-result[-1]>=4:
            result.append(i)
    return result


def curate(source,group,arm):
    if arm=='original':
        return source,{}
    if arm not in ARMS:
        raise ValueError(arm)
    contexts,labels,values,targets=source
    grouped=arm in ('grouped','combined')
    stable=arm in ('stable','combined')
    chosen={}
    seen=set()
    for c in sorted(contexts,key=lambda c:order(c['video_id'])):
        key=c['video_id']
        y=targets[key].clone()
        t=np.array([v['t_s'] for v in c['records']])
        onset=labels[key]['contact_s']
        if stable and onset is not None:
            lead=onset-t
            y[(y==1)&torch.from_numpy((lead<1.4)|(lead>2.6))]=-1
            y[(y==0)&torch.from_numpy(lead<3.4)]=-1
        if grouped:
            if group[key] in seen:
                y.fill_(-1)
            else:
                seen.add(group[key])
                keep=[]
                pos=np.flatnonzero(y.numpy()==1)
                if len(pos):
                    anchor=min(pos,key=lambda i:abs(onset-t[i]-2))
                    keep.append(anchor)
                neg=np.flatnonzero(y.numpy()==0)
                if keep:
                    neg=neg[neg<=keep[0]-4]
                keep.extend(thin(t,neg))
                mask=torch.ones(len(y),dtype=torch.bool)
                mask[keep]=False
                y[mask]=-1
        chosen[key]=y
    # Preserve matrix ordering and all original input histories.
    changed={k:chosen[k] for k in values}
    audit={k:[int(v) for v in y] for k,y in changed.items()}
    return (contexts,labels,values,changed),audit


def subset(source,keys):
    return ([c for c in source[0] if c['video_id'] in keys],
            *({k:v for k,v in d.items() if k in keys} for d in source[1:]))


def grouped_cv(source,curated,groups):
    mapping={}
    for has_event in (True,False):
        subset_groups={groups[k] for k,v in source[1].items() if (v['contact_s'] is not None)==has_event}
        for i,g in enumerate(sorted(subset_groups,key=order)):
            mapping[g]=i%5
    held_scores={}
    for i in range(5):
        held={k for k in source[1] if mapping[groups[k]]==i}
        fit=set(source[1])-held
        if {groups[k] for k in fit}&{groups[k] for k in held}:
            raise ValueError('Source overlap')
        forest=rf.fit(subset(curated,fit))
        batch=subset(source,held)
        held_scores.update(zip(batch[2],rf.predict(forest,batch),strict=True))
    return rf.paired_rank(source,[held_scores[k] for k in source[2]])


def select_arm(entries):
    def rank(k):
        stats=entries[k]['dev']
        return (stats['timely'],stats['stable'],-stats['false_alarms'],
                -stats['premature'],entries[k]['group_cv']['mean'])
    return max(ARMS[1:],key=rank)


def run(out):
    plan=raw.read(raw.ROOT/'plan.json')
    if raw.sha256(raw.LOCK)!=plan['locked'] or raw.sha256(raw.REFERENCE)!=plan['reference']:
        raise ValueError('Roster changed')
    out.mkdir(parents=True,exist_ok=False)
    rows=plan['rows']
    group={r['key']:r['group'] for r in rows}
    if len(set(group.values()))!=sum(len({r['group'] for r in rows if r['role']==part})
                                     for part in ('fit','dev','eval')):
        raise ValueError('Group reused across partitions')
    training,dev=[raw.load(rows,part) for part in ('fit','dev')]
    results={}
    forests={}
    for arm in ARMS:
        dataset,audit=curate(training,group,arm)
        counts=Counter(int(v) for a in dataset[3].values() for v in a)
        if audit:
            raw.write_json(out/(arm+'_provisional.json'),dict(verified=False,
                source='existing UBI weak labels',ignored_value=-1,targets=audit))
        cv=grouped_cv(training,dataset,group)
        forest=rf.fit(dataset)
        forests[arm]=forest
        scores=rf.predict(forest,dev)
        choice,_=raw.select(dev,scores,1)
        results[arm]=dict(positive=counts[1],negative=counts[0],dev=choice,
            training_rank=rf.paired_rank(training,rf.predict(forest,training)),
            group_cv=cv,development_rank=rf.paired_rank(dev,scores))
        print(arm,results[arm],flush=True)
        raw.write_json(out/(arm+'.json'),results[arm])
    winner=select_arm(results)
    raw.write_json(out/'selection.json',dict(selected=winner,arms=results,
        plan_sha256=raw.sha256(raw.ROOT/'plan.json'),implementation_sha256=raw.sha256(rf.__file__)))
    raw.write_json(out/'forest.json',dict(trees=forests[winner],arm=winner))
    validation=raw.load(rows,'eval')
    reference=raw.read(raw.ROOT/'forest/comparison.json')
    stats,records=raw.evaluate(validation,rf.predict(forests[winner],validation),results[winner]['dev']['level'])
    for row in records:
        row['proxy_time_s']=row.pop('contact_s')
    def roster(rr):
        return [(r['source'],r['start_s'],r['end_s'],r['proxy_time_s']) for r in rr]
    if roster(records)!=roster(reference['records']):
        raise ValueError('Comparison sources differ')
    summary=dict(reference['summary'],curated=stats)
    raw.write_json(out/'comparison.json',dict(selected=winner,summary=summary,records=records,
        verified_contact=False,locked_test_used=False))
    print('Selected',winner,stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=raw.ROOT/'supervision')
    torch.set_num_threads(3)
    run(parser.parse_args().out)
