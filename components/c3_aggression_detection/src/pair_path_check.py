"""Independent scene-wise error comparison. No threshold updates."""
from src.pair_path_trial import pp,dr,OUT,write_csv
import numpy as np


def run():
    data=dr.study.sup.prepare()
    rows=[]
    for s in (0,1):
        train=[k for k,v in data.items() if v['scene']!=s]
        a,b=pp.examples(data,train)
        w=pp.fit_path(a,b)
        static=pp.fit_path(a[:,:16],b)
        for k,v in data.items():
            if v['scene']!=s:
                continue
            x,y=pp.examples(data,[k])
            def mse(f):
                return float(np.mean((y-f)**2))
            rows.append(dict(source=k,scene=s,n=len(x),mean=mse(b.mean(0)),hold=mse(pp.hold(x)),
                             static=mse(pp.predict(x[:,:16],static)),full=mse(pp.predict(x,w))))
    write_csv(OUT/'ablation.csv',rows)
    for name in ('mean','hold','static','full'):
        print(name,np.average([r[name] for r in rows],weights=[r['n'] for r in rows]),
              sum(r['full']<r[name] for r in rows))


if __name__=='__main__':
    run()
