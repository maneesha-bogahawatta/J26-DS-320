"""Online-capable, proposal-only spatial negatives without tracking. Exploratory replay."""
import time
import cv2
import torch
from torch.nn import functional as F
from src import region_witness as w
from src.foundation_io import sha256,write_json

OUT=w.OUT/'specificity'


def opposite(xy):
    x,y=xy
    if not 0<=x<=20 or not 0<=y<=6:
        raise ValueError('Bad crop')
    # Opposite horizontal edge, same elevation. At most two of twelve columns overlap.
    return [20 if x<=10 else 0,y]


def accept(q):
    if q.shape!=(3,4) or not torch.isfinite(q).all():
        raise ValueError('Invalid paired evidence')
    now,away,past=q
    votes=now>0
    spatial=votes&(now>away)
    rising=votes&(now>past)
    return dict(language=int(votes.sum())>=3,spatial=int(spatial.sum())>=3,
                rising=int(rising.sum())>=3,specific=int((spatial&rising).sum())>=3)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    prior=w.OUT/'evidence.json'
    write_json(OUT/'plan.json',dict(script=sha256(__file__),input=sha256(prior),source=sha256(w.__file__),
               axis=sha256(w.tiles.gate.OUT/'axes.json'),primary='spatial',posthoc=True,
               threshold='3/4 positive margins exceeding same-height opposite-edge crop'))
    encoder=w.pc.vision()
    axis=torch.tensor(w.read(w.tiles.gate.OUT/'axes.json'),dtype=torch.double)
    evidence=w.read(prior)
    source=w.g.run.m.fc.sources()
    items=[]
    for k in sorted({r['key'] for r in evidence}):
        entries=[r for r in evidence if r['key']==k]
        r=source[k]
        if sha256(r['video'])!=r['digest']:
            raise ValueError('Changed video')
        with w.np.load(w.g.run.m.fc.ROOT/(k+'.npz')) as z:
            idx=z['idx'].tolist()
            cuts=z['segment'].tolist()
        wanted=set()
        for e in entries:
            j=idx.index(e['frame'])
            if j<1 or cuts[j]!=cuts[j-1] or r['times'][j]!=e['t']:
                raise ValueError('History mismatch')
            wanted.update(idx[j-1:j+1])
        images=dict(w.g.run.m.fc.view.frames(r['video'],wanted))
        for e in entries:
            j=idx.index(e['frame'])
            path=OUT/'cache'/f"{k}_{e['frame']}_{e['xy'][0]}_{e['xy'][1]}.json"
            if not path.exists():
                def project(n,xy):
                    x=w.pc.cp.vm.am.encode(w.focus(images[n],xy,0),*encoder)
                    return F.normalize(torch.from_numpy(x).double(),dim=0)@axis.T
                start=time.perf_counter()
                q=torch.stack([project(idx[j],e['xy']),project(idx[j],opposite(e['xy'])),
                               project(idx[j-1],e['xy'])])
                decisions=accept(q)
                write_json(path,dict(**decisions,margins=q.tolist(),seconds=time.perf_counter()-start))
            check=w.read(path)
            if check['language']!=e['language']:
                raise ValueError('Witness drift')
            items.append(dict(key=k,fold=e['fold'],t=e['t'],**check))
    lookup={(v['key'],v['fold'],v['t']):v for v in items}
    rows=w.read(w.BASE)['rows']
    policies=['language','spatial','rising','specific']
    for r in rows:
        for mode in policies:
            filtered=[t for t in r['both'] if lookup[r['key'],r['fold'],t][mode]]
            r['region_'+mode]=w.g.trial.rec.merge(r['motion_only_guard'],filtered)
    table=w.g.trial.rec.evaluate(rows,['motion_only_guard',*['region_'+m for m in policies]])
    write_json(OUT/'results.json',dict(rows=rows,table=table,items=items))
    print(table)


if __name__=='__main__':
    run()
