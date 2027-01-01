"""Paired out-of-fold scores. Use each control once in the main estimate."""
import argparse
from pathlib import Path
import torch
from src.redid26_v1_cv import DEFAULT, PREV, WORK, P, study, raw, split_plan, verify_ids, fights
from src.redid26_study import ResidualNet, load, subset


def assign(controls):
    ids=sorted(controls,key=P.order)
    if len(ids)!=18 or len(set(ids))!=18:
        raise ValueError('Invalid control roster')
    return [ids[i::5] for i in range(5)]


def v1_replay(root,fold,ids,roster,batches):
    receipt=raw.read(root/'receipt.json')
    if receipt['held']!=fold[2] or receipt['sha']!=raw.sha256(root/'v1/experimental_head.pt'):
        raise ValueError('V1 mismatch')
    model,state=study.previous.load_model(root/'v1')
    verify_ids(state,fold)
    if set(ids).intersection(state['fit_ids']+state['dev_ids']):
        raise ValueError('Evaluation overlap')
    results=[]
    for contexts,d,e in batches:
        cs=[c for c in contexts if c['video_id'] in ids]
        if not cs:
            continue
        predictions=P.forecasts(cs,model,d,e,feature_loader=lambda c,d,r:P.features_for(c,d,r,pose=False))
        cropped=[]
        labels={}
        for j,c in enumerate(cs):
            key=c['video_id']
            r=roster[key]
            if c['start']!=0 or c['end']<r['end']-1e-6 or c.get('source_sha256',r['digest'])!=r['digest']:
                raise ValueError('Incompatible source '+key)
            n=sum(v['t_s']<r['end'] for v in c['records'])
            if not n or not any(v is not None for v in predictions[j][:n]):
                raise ValueError('No predictions '+key)
            cropped.append(dict(c,end=r['end'],records=c['records'][:n]))
            predictions[j]=predictions[j][:n]
            labels[key]=dict(contact_s=r['onset'],frame_interval_s=1/r['fps'],kind=r['group'])
        report,_=P.replay(cropped,predictions,labels,state['threshold'],scene_identity=True)
        results.extend(report['sources'])
    if sorted(ids)!=sorted(r['source'] for r in results):
        raise ValueError('Incomplete replay')
    return results


def residual_replay(i,ids,data):
    nets=[]
    for state in torch.load(PREV/f'fold{i}.pt',map_location='cpu',weights_only=True):
        net=ResidualNet(state['mean'].shape[1])
        net.load_state_dict(state)
        nets.append(net.eval())
    selected=subset(data,ids)
    _,rows=raw.evaluate(selected,raw.predict(nets,selected),raw.read(PREV/f'dev{i}.json')['level'])
    return rows


def validate(rows,roster,ids):
    if sorted(r['source'] for r in rows)!=sorted(ids):
        raise ValueError('Unpaired rows')
    for r in rows:
        ref=roster[r['source']]
        if (abs(r['start_s'])>1e-8 or r['end_s']!=ref['end'] or r['contact_s']!=ref['onset']
                or any(not 0<=t<ref['end'] for t in r['warnings'])):
            raise ValueError('Invalid evaluation period')


def aggregate(rows):
    summary=raw.summarize(rows)
    positives=[r for r in rows if r['contact_s'] is not None]
    summary['safe_first']=sum(bool(r['warnings']) and
        1+r['frame_interval_s']<=r['contact_s']-r['warnings'][0]<=3-r['frame_interval_s'] for r in positives)
    summary['by_control']={}
    for prefix in ('dancing','avenue'):
        subset=[r for r in rows if r['source'].startswith(prefix)]
        seconds=sum(r['end_s'] for r in subset)
        count=sum(len(r['warnings']) for r in subset)
        summary['by_control'][prefix]=dict(n=len(subset),seconds=seconds,alarms=count)
    return summary


def compare(out):
    roster,splits=split_plan()
    protocol=raw.read(out/'protocol.json')
    if (protocol['split_sha']!=raw.sha256(PREV/'plan.json') or
        protocol['residual_sha']!=raw.sha256(PREV/'results.json') or
        protocol['v1_sha']!=raw.sha256(study.data.V1/'experimental_head.pt')):
        raise ValueError('Study changed')
    ctrl=assign(splits[0][3])
    data=load(list(roster.values()))
    batches=[study.bundle(study.OUT/name) for name in
             ('whole_recording_pilot_v1','whole_recording_expanded_v1','redid_dancing_screen_v1','avenue_controls_20261216')]
    batches.append(study.bundle(WORK))
    old=raw.read(PREV/'results.json')
    old_res={r['source']:r['warnings'] for r in old['held_out']+old['paired_records']}
    old_v1={r['source']:r['warnings'] for r in raw.read(PREV/'v1.json')}
    paired={'V1':[],'Residual':[]}
    folds=[]
    for i,split in enumerate(splits):
        held,controls=split[2:]
        ids=held+controls
        runs=dict(V1=v1_replay(out/str(i),fights(split),ids,roster,batches),
                  Residual=residual_replay(i,ids,data))
        report=dict(fold=i,held=held,controls=ctrl[i])
        for name,records in runs.items():
            validate(records,roster,ids)
            for r in records:
                k=r['source']
                if name=='Residual' and (i==0 or k in held) and r['warnings']!=old_res[k]:
                    raise ValueError('Residual replay changed')
                if name=='V1' and i==0 and r['warnings']!=old_v1[k]:
                    raise ValueError('Original V1 replay changed')
            chosen=[dict(r,fold=i) for r in records if r['source'] in held+ctrl[i]]
            paired[name].extend(chosen)
            report[name]=dict(unique=raw.summarize(chosen),all_controls=raw.summarize(records))
        folds.append(report)
    expected=[r['key'] for r in roster.values() if r['onset'] is not None]+splits[0][3]
    summary={}
    for name,records in paired.items():
        validate(records,roster,expected)
        summary[name]=aggregate(records)
        summary[name]['mean_rate_same_controls']=sum(f[name]['all_controls']['per_hour'] for f in folds)/5
    raw.write_json(out/'comparison.json',dict(summary=summary,folds=folds,records=paired,
                    manually_added_labels=False,previously_seen_cohort=True))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    torch.set_num_threads(2)
    compare(parser.parse_args().out)
