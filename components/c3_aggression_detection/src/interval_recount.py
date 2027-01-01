"""Fixed extra control exposure and independent paired recount for the paper."""
import json
from pathlib import Path
import torch
from src.interval_transfer import DEFAULT,raw,b,study,score,representation
from src.lock_splits import load_locked

NORMAL=Path('outputs/interval_normal_20261219')


def extra():
    cache={}
    locked={r['video_id']:r for r in load_locked(b.P.LOCKED)}
    for batch in ('pilot','expanded','coldstart','long_control'):
        cs,d,e=study.bundle(Path('outputs')/('whole_recording_'+batch+'_v1'))
        for c in cs:
            k=c['video_id']
            if not k.startswith('n_'):
                continue
            if locked[k]['split']!='val' or k in cache:
                raise ValueError('Validation roster')
            i,x=b.P.features_for(c,d,e,pose=False)
            cache[k]=(c,i,torch.from_numpy(x).double(),dict(kind='ubi_val_negative',contact_s=None,frame_interval_s=0.))
    if len(cache)!=9:
        raise ValueError('Control count')
    return cache


def v1(cache,keys,fold):
    path=b.DEFAULT/str(fold)
    if raw.sha256(path/'v1/experimental_head.pt')!=raw.read(path/'receipt.json')['sha']:
        raise ValueError('Reference hash')
    model,s=study.previous.load_model(path/'v1')
    if set(keys)&set(s['fit_ids']+s['dev_ids']):
        raise ValueError('Overlap')
    cs,ls,scores=[],{},[]
    with torch.no_grad():
        for k in keys:
            c,idx,x,l=cache[k]
            cs.append(c)
            ls[k]=l
            vals=[None]*len(c['records'])
            for i,v in zip(idx,model(x.float()).sigmoid().flatten().tolist(),strict=True):
                vals[i]=v
            scores.append(vals)
    return raw.replay(cs,scores,ls,s['threshold'],scene_identity=True)[0]['sources']


def run():
    cache=extra()
    bank={k:representation(v[2]) for k,v in cache.items()}
    keys=sorted(cache,key=b.P.order)
    result={}
    roster,splits=b.split_plan()
    main=b.inputs(roster)
    for folder in (DEFAULT,NORMAL,Path('outputs/interval_margin_20261219')):
        records=raw.read(folder/'comparison.json')['records']
        for name,rr in records.items():
            tag='V1' if name=='V1' else folder.name+'_'+name
            if tag in result:
                continue
            control=[]
            for fold in range(5):
                ids=keys[fold::5]
                if name=='V1':
                    expected=[r for r in rr if r['fold']==fold]
                    replay=v1(main,[r['source'] for r in expected],fold)
                    if any(x['warnings']!=y['warnings'] for x,y in zip(expected,replay,strict=True)):
                        raise ValueError('V1 replay drift')
                    new=v1(cache,ids,fold)
                else:
                    model=torch.load(folder/f'{name}{fold}.pt',weights_only=True,map_location='cpu')
                    data,scores=score(cache,bank,ids,model)
                    new=raw.replay(data[0],scores,data[1],model['level'],scene_identity=True)[0]['sources']
                control.extend(dict(r,fold=fold) for r in new)
            if sorted(r['source'] for r in control)!=sorted(keys):
                raise ValueError('Repeated extra controls')
            count=sum(len(r['warnings']) for r in control)
            seconds=sum(r['end_s']-r['start_s'] for r in control)
            main_stats=b.recount(rr,splits,roster)
            result[tag]=dict(main=main_stats,extra_seconds=seconds,extra_alarms=count,
                extra_per_hour=count*3600/seconds,extra_rows=control)
            print(tag,main_stats['timely'],main_stats['false_alarms'],count,seconds,flush=True)
    raw.write_json(NORMAL/'all_variants_recount.json',result)


if __name__=='__main__':
    torch.set_num_threads(3)
    run()
