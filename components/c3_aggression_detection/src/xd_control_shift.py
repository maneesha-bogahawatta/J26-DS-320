"""Dataset membership audit on normal recordings only, independent of the model fit."""
from src.xd_style_study import BASE, OUT, raw, Path
import numpy as np


def descriptors(root, rows, split):
    hashes=raw.read(root/(split+'.json'))
    values=[]
    for r in rows:
        if r['role']!=split or r['onset'] is not None or r['end']-r['start']<16-1e-6:
            continue
        path=root/'samples'/(r['key']+'.npz')
        if raw.sha256(path)!=hashes[r['key']]:
            raise ValueError('Digest mismatch')
        with np.load(path,allow_pickle=False) as a:
            x=raw.windows(a['frames'][:80])
        values.append(np.log1p(np.r_[x.mean((0,2)),x.std((0,2))]*100))
    return np.stack(values)


def domain_auc(a,b):
    rng=np.random.default_rng(1712)
    groups=[np.array_split(rng.permutation(len(v)),5) for v in (a,b)]
    num=den=0
    for ia,ib in zip(*groups):
        x,y=np.delete(a,ia,0),np.delete(b,ib,0)
        scale=np.vstack([x,y]).std(0).clip(.001)
        direction=(y.mean(0)-x.mean(0))/scale**2
        delta=(b[ib]@direction)[:,None]-(a[ia]@direction)[None,:]
        num+=float((delta>0).sum()+.5*(delta==0).sum())
        den+=delta.size
    return num/den


if __name__=='__main__':
    a=descriptors(BASE,raw.read(BASE/'plan.json')['rows'],'dev')
    b=descriptors(OUT,raw.read(OUT/'external.json'),'eval')
    result=dict(ubi=len(a),xd=len(b),duration_seconds=16,domain_auc=domain_auc(a,b),
                task='dataset membership, controls only',used_for_model_selection=False)
    print(result)
    raw.write_json(Path('outputs/xd_style_20261217/shift.json'),result)
