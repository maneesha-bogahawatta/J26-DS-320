"""One exploratory decision per independent clip start. No verified positives."""
import json
import csv
import numpy as np
import torch
from src.bus_study import OUT, fit, measurements, vector


def prefix(pose):
    # Take only the first observation. Repeat to reuse the clip aggregation
    # function with zero variation, without reading any later observations.
    first=measurements(pose[0])
    return vector([first,first])


def run():
    with (OUT/'provisional.csv').open() as f:
        rows=list(csv.DictReader(f))
    cases={'train':[], 'test':[]}
    seen=set()
    for r in rows:
        if r['sha256'] in seen:
            continue
        seen.add(r['sha256'])
        t=float(r['provisional_s'] or 0.)
        if r['violent']=='1' and not 1<=t<=3:
            continue
        if r['violent']=='0' and (int(r['frames'])-1)/float(r['fps'])<1:
            continue
        with np.load(OUT/'poses'/(r['clip'][:-4]+'.npz'),allow_pickle=False) as f:
            cases[r['split']].append((prefix(f['pose']),int(r['violent']),float(r['seconds'])))
    summary={k:dict(positive=sum(y for _,y,_ in v),negative=sum(1-y for _,y,_ in v))
             for k,v in cases.items()}
    if min(summary['train'].values())>=2:
        x,y,_=zip(*cases['train'])
        state=fit(torch.tensor(np.stack(x),dtype=torch.float64),torch.tensor(y,dtype=torch.float64))
        torch.save(dict(task='provisional_clip_start_only',state=state),OUT/'prefix.pt')
        x,y,seconds=zip(*cases['test'])
        y=np.array(y)
        pred=(((torch.tensor(np.stack(x))-state['mean'])/state['std'])@state['w']+state['b']>=0).numpy()
        tp=int(np.sum(pred & (y==1)))
        fp=int(np.sum(pred & (y==0)))
        exposure=float(np.sum(np.array(seconds)[y==0]))
        summary.update(tp=tp,fp=fp,negative_seconds=exposure,
                       provisional_recall=tp/int(y.sum()) if y.sum() else None,
                       clip_start_fp_per_hour=fp*3600/exposure if exposure else None)
    else:
        summary['blocked']='Fewer than two eligible training examples in one class'
    (OUT/'prefix.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    run()
