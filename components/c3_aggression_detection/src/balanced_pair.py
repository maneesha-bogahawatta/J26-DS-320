"""Recording-balanced kernel densities for competing interaction types, CPU only."""
from pathlib import Path
import numpy as np
from src import fixed_pair_memory as fm
from src.foundation_io import sha256,write_json

OUT=Path('outputs/balanced_pair_v1')
KINDS=('physical','social','other','quiet')
MODES=('balanced','empirical')


class Density:
    def __init__(self,data):
        self.keys=sorted(data)
        rows=[(k,r) for k in self.keys for r in data[k]['rows']]
        x=np.array([r['x'][fm.COLS] for _,r in rows])
        self.scale=x.std(0).clip(.08)
        self.x=x/self.scale
        self.weights=np.zeros((len(rows),4))
        for i,kind in enumerate(KINDS):
            counts=fm.Counter(k for k,r in rows if r['kind']==kind)
            if len(counts)<2:
                raise ValueError('Insufficient independent sequences')
            for j,(k,r) in enumerate(rows):
                if r['kind']==kind:
                    self.weights[j,i]=1/(len(counts)*counts[k])
        self.empirical=(self.weights>0).astype(float)/len(rows)

    def score(self,x):
        delta=self.x-x[fm.COLS]/self.scale
        # RBF with unit expected squared distance per channel.
        logw=-np.einsum('ij,ij->i',delta,delta)/(2*len(fm.COLS))
        kernel=np.exp(logw-logw.max())
        out={}
        for mode,w in zip(MODES,(self.weights,self.empirical)):
            q=kernel@w
            out[mode]=float(q[0]/q.sum())
        return out


def stream(frames,model):
    prev={}
    trace=[]
    for f in frames:
        now={}
        best={k:(0.,None) for k in MODES}
        for pair,(x,n) in f['pairs'].items():
            if n<1:
                continue
            value=model.score(x)
            now[pair]=(f['t'],f['segment'],value)
            if pair not in prev:
                continue
            t,s,prior=prev[pair]
            if s!=f['segment'] or not 0<f['t']-t<=.65:
                continue
            for k in MODES:
                score=min(prior[k],value[k])
                if score>best[k][0]:
                    best[k]=(score,pair)
        trace.append((f['t'],best))
        prev=now
    return trace


def fit(data):
    # Calibrate on the maximum pre-window score of each omitted training sequence.
    maxima={k:[] for k in MODES}
    for held,row in sorted(data.items()):
        model=Density({k:r for k,r in data.items() if k!=held})
        trace=stream((f for f in row['frames'] if f['t']<row['first']-3),model)
        for k in MODES:
            maxima[k].append(max((v[k][0] for _,v in trace),default=0.))
    return {k:float(np.quantile(v,.9,method='higher')) for k,v in maxima.items()}


def run():
    from src import dyad_model as dm
    write_json(OUT/'plan.json',dict(code=sha256(__file__),features=sha256(fm.df.__file__),
        memory=sha256(fm.__file__),supervision=sha256(fm.sup.__file__),policy=sha256(dm.__file__),
        labels=sha256(fm.sup.inp.iv.DATA/'labels.xls'),sources=sha256(fm.sup.inp.UT/'hashes.json'),
        primary='balanced',reference='empirical',cut='LOO 90th percentile pre-window maxima',
        minimum_ticks=2,cooldown=5,manual=False))
    data=fm.sup.prepare()
    oof=[]
    for scene in sorted({r['scene'] for r in data.values()}):
        train={k:r for k,r in data.items() if r['scene']!=scene}
        model=Density(train)
        levels=fit(train)
        for key,r in data.items():
            if key in train:
                continue
            tr=stream((f for f in r['frames'] if f['t']<r['first']),model)
            for k in MODES:
                w=dm.emit(tr,k,levels[k])
                lead=r['first']-w[0] if w else None
                status='silent' if lead is None else 'premature' if lead>3 else 'timely' if lead>=1 else 'late'
                oof.append(dict(key=key,mode=k,level=levels[k],lead=lead,status=status))
    levels=fit(data)
    write_json(OUT/'fit.json',dict(plan=sha256(OUT/'plan.json'),levels=levels,ut=oof))
    print(levels,fm.Counter((r['mode'],r['status']) for r in oof))


if __name__=='__main__':
    run()
