"""Learn delayed pair attribution in UT. Evaluate each scene with the other scene's model."""
from collections import Counter
import numpy as np
import torch
from src import dyad_supervision as sup, dyad_model as dm, dyad_inputs as inp
from src.foundation_io import sha256,write_json,write_csv

OUT=inp.ROOT/'heads'
read=inp.read


def strength(frame,pair):
    a,b=[frame['boxes'][i] for i in pair]
    return float((a[3]-a[1])*a[4]+(b[3]-b[1])*b[4])


def estimate(data,keys,model):
    if set(model['train'])&set(keys):
        raise ValueError('Training overlap')
    diagnostics=[]
    for k in keys:
        rows=data[k]['rows']
        for j in sorted({r['j'] for r in rows if r['kind']=='other'}):
            candidates=[r for r in rows if r['j']==j]
            if not any(r['kind'] in ('physical','social') for r in candidates):
                continue
            ranks=[]
            for r in candidates:
                pred=dm.estimates(model,r['x'])
                ranks.append(dict(**pred,largest=strength(data[k]['frames'][j],r['pair']),nearest=-r['x'][0]))
            item=dict(source=k,j=j,choices=len(candidates))
            for mode in ranks[0]:
                best=max(v[mode] for v in ranks)
                matched=[r['kind']!='other' for r,v in zip(candidates,ranks) if v[mode]==best]
                item[mode]=float(np.mean(matched))
            diagnostics.append(item)
    return diagnostics


def run():
    torch.set_num_threads(1)
    write_json(OUT/'plan.json',dict(script=sha256(__file__),input=sha256(inp.UT/'hashes.json'),
        supervision=sha256(sup.__file__),features=sha256(dm.df.__file__),model=sha256(dm.__file__),
        workbook=sha256(inp.iv.DATA/'labels.xls'),primary='two_stage',comparison=['direct','static'],
        proxy='UT annotated activity start',timing='first warning 1-3s',new_labels=False))
    data=sup.prepare()
    oof,selection=[],[]
    for scene in (0,1):
        train=[k for k,v in data.items() if v['scene']!=scene]
        held=[k for k,v in data.items() if v['scene']==scene]
        m=dm.train(data,train)
        write_json(OUT/f'scene{scene}.json',m)
        selection.extend(estimate(data,held,m))
        traces={k:dm.trace(row['frames'],m) for k,row in data.items()}
        for mode in dm.MODES:
            # One cutoff using training-scene prefixes only. No held-out time selection.
            floor=max((r[mode][0] for k in train for t,r in traces[k] if t<data[k]['first']-3),default=0.)
            for k in held:
                boundary=data[k]['first']
                warnings=dm.emit([(t,r) for t,r in traces[k] if t<boundary],mode,floor)
                lead=boundary-warnings[0] if warnings else None
                status='silent' if lead is None else 'early' if lead>3 else 'late' if lead<1 else 'timely'
                oof.append(dict(scene=scene,key=k,mode=mode,level=floor,first=boundary,lead=lead,status=status))
    ids=sorted({r['source'] for r in selection})
    stats={}
    for mode in ('largest','nearest','engage','physical','two_stage','direct','static'):
        by_source={k:float(np.mean([r[mode] for r in selection if r['source']==k])) for k in ids}
        stats[mode]=dict(n=len(ids),frames=len(selection),mean=float(np.mean(list(by_source.values()))),
                         per_source=by_source)
    clock={mode:dict(Counter(r['status'] for r in oof if r['mode']==mode)) for mode in dm.MODES}
    summary=dict(localization=stats,proxy=clock,linked=sum(v['links'] for v in data.values()),
                 observations=dict(Counter(r['kind'] for v in data.values() for r in v['rows'])),
                 frames=sum(len(v['frames']) for v in data.values()))
    write_csv(OUT/'competition.csv',selection)
    write_csv(OUT/'activity_start.csv',oof)
    write_json(OUT/'summary.json',summary)
    write_json(OUT/'all.json',dm.train(data,list(data)))
    write_json(OUT/'frozen.json',{p:sha256(OUT/p) for p in ('all.json','scene0.json','scene1.json','plan.json')})
    print(summary['observations'],summary['frames'],summary['linked'],clock)
    print(len(ids),len(selection),{k:round(v['mean'],4) for k,v in stats.items()})


if __name__=='__main__':
    run()
