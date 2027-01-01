"""Replay fixed flow heads on observed and temporally permuted histories."""
import torch
from torch import nn
from statistics import mean
from src import flow_area_trial as a
from src.foundation_io import sha256,write_json


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    data=a.m.load()
    rows=a.read(a.OUT/'events.json')
    out=[]
    for i in range(5):
        for mode in a.MODES:
            record=a.read(a.OUT/f'{mode}_{i}.json')
            nets=[]
            for weights in record['nets']:
                net=nn.Sequential(nn.Linear(60,16),nn.SiLU(),nn.Linear(16,1))
                net.load_state_dict({k:torch.tensor(v) for k,v in weights.items()})
                nets.append(net.eval())
            for r in rows:
                if r['fold']!=i or r['contact'] is None:
                    continue
                k=r['key']
                if k in record['train']+record['dev']:
                    raise ValueError('Overlap')
                x,t,c,_=data[k]
                def predict(v):
                    feats=a.encode(v,mode)
                    return torch.stack([net(feats).mean(1) for net in nets]).mean(0).flatten()
                scores=predict(x)
                reverse=predict(x.reshape(len(x),3,3,12,12).flip(1).reshape_as(x))
                level=record['level']
                if a.m.prior.alarms(scores.tolist(),t.tolist(),level)!=r[mode]:
                    raise ValueError('Replay drift')
                if mode=='magnitude':
                    torch.testing.assert_close(scores,reverse,atol=1e-5,rtol=1e-5)
                on=(c-t>=1)&(c-t<=3)
                prior=c-t>3
                if not on.any():
                    continue
                def rank(z):
                    if not prior.any():
                        return None
                    d=z[on,None]-z[None,prior]
                    return float(((d>0).double()+.5*(d==0)).mean())
                out.append(dict(key=k,mode=mode,rank=rank(scores),reversed_rank=rank(reverse),
                                crossed=bool((scores[on]>level).any()),
                                peak_above_prior=bool(scores[on].max()>scores[prior].max()) if prior.any() else None))
    results={}
    for mode in a.MODES:
        part=[r for r in out if r['mode']==mode]
        paired=[r for r in part if r['rank'] is not None]
        results[mode]=dict(n=len(paired),rank=mean(r['rank'] for r in paired),
            reversed_rank=mean(r['reversed_rank'] for r in paired),crossed=sum(r['crossed'] for r in part),
            higher=sum(r['peak_above_prior'] for r in paired))
    write_json(a.OUT/'audit.json',dict(code=sha256(__file__),events=sha256(a.OUT/'events.json'),rows=out,results=results))
    print(results)


if __name__=='__main__':
    main()
