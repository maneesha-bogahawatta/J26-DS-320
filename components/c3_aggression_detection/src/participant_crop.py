"""Post-hoc spatial ablation with frozen temporal scoring and calibration."""
import torch
from src import participant_trial as trial, paired_tile_trial as paired
from src.foundation_io import write_json, sha256

f, m, rec, read, OUT = trial.f, trial.m, trial.rec, trial.read, trial.OUT


def crop(x, xy):
    if xy.shape!=(len(x),2) or (xy<0).any() or (xy[:,0]>20).any() or (xy[:,1]>6).any():
        raise ValueError('Invalid location')
    return x.unfold(2,12,1).unfold(3,12,1)[torch.arange(len(x)),:,xy[:,1],xy[:,0]]


def run():
    torch.set_num_threads(1)
    rows=read(rec.OUT/'events.json')
    plan,_,_,_=m.prior.fit.prepare()
    data=f.inputs()
    used={r['key'] for r in rows}
    result={}
    for method in ('motion','center'):
        tiles={}
        for k in used:
            x,t,c,xy,_=data[k]
            pos=xy if method=='motion' else torch.tensor([10,3]).expand(len(x),2)
            tiles[k]=(crop(x,pos),t,c,pos)
        histories=dict(rec.histories(tiles))
        for i in range(5):
            train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
            nets,level,excluded=paired.model('previous',i)
            if excluded!=set(train+dev):
                raise ValueError('Unexpected training data')
            for r in rows:
                if r['fold']!=i:
                    continue
                trial.check(r,train,dev,held,data)
                k=r['key']
                x,t,_,_=tiles[k]
                novel=torch.tensor([histories[k][v]['novel'] for v in t.tolist()],dtype=torch.bool)
                branch=paired.infer(nets,level,(x,t,novel))['motion']
                r[method]=rec.merge(r['contrast'],branch)
                if method=='motion' and r[method]!=r['motion_only_guard']:
                    raise ValueError('Failed baseline replay')
                if method=='center':
                    r['union']=rec.merge(r['motion'],branch)
    result['events']=rec.evaluate(rows,['motion','center','union'])
    result['script']=sha256(__file__)
    write_json(OUT/'crop_events.json',rows)
    write_json(OUT/'crop_report.json',result)
    print(result)


if __name__=='__main__':
    run()
