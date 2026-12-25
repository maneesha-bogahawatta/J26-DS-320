"""Threshold-free, within-recording comparison of target and earlier scores."""
import torch
from src import paired_tile_trial as tr
from src.foundation_io import write_csv

m=tr.m


def rank(z,t,c):
    if len(z)!=len(t) or not torch.isfinite(z).all() or (t>=c).any():
        raise ValueError('Bad pre-contact evidence')
    lead=c-t
    target=z[(lead>=1.2)&(lead<=3.2)]
    early=z[lead>4.2]
    if not len(target) or not len(early):
        return None
    delta=target[:,None]-early[None,:]
    return float(((delta>0).float()+.5*(delta==0)).mean())


def main():
    torch.set_num_threads(1)
    primary=m.load()
    sources=m.fc.sources()
    plan,_,_,labels=m.prior.fit.prepare()
    shifted={k:tr.f.load(k,sources[k]['digest']) for k in labels if labels[k] is not None}
    rows=[]
    for i in range(5):
        train,dev,held=m.prior.fit.d.dt.partitions(plan,i)
        for mode in tr.MODES:
            nets,level,excluded=tr.model(mode,i)
            for group,ids in [('train',train),('held',held)]:
                for k in ids:
                    c=labels.get(k)
                    if c is None:
                        continue
                    if (k in excluded)!=(group=='train'):
                        raise ValueError('Split')
                    record=dict(key=k,fold=i,model=mode,group=group)
                    for clock,data in zip(tr.CLOCKS,(primary[k],shifted[k])):
                        x,t=data[:2]
                        z=m.predict(nets,x)
                        record[clock]=rank(z,t,c)
                        record[clock+'_cross']=bool((z[((c-t)>=1.2)&((c-t)<=3.2)]>level).any())
                    rows.append(record)
    results=[]
    for group in ('train','held'):
        for mode in tr.MODES:
            pop=[r for r in rows if r['group']==group and r['model']==mode]
            both=[r for r in pop if all(r[c] is not None for c in tr.CLOCKS)]
            results.append(dict(group=group,model=mode,eligible=len(both),total=len(pop),
                **{c:sum(r[c] for r in both)/len(both) for c in tr.CLOCKS},
                both_cross=sum(r['original_cross'] and r['shifted_cross'] for r in pop)))
    write_csv(tr.OUT/'ranks.csv',rows)
    write_csv(tr.OUT/'gap.csv',results)
    print(results)


if __name__=='__main__':
    main()
