"""Tighten the spatial model using only fold-local normal and early training scores."""
import torch
import numpy as np
from src import backward_guard as g
from src.foundation_io import sha256,write_json

OUT=g.OUT/'calibration'


def thresholds(nets,state,data):
    normal=[state['level']]
    early=[]
    for k in state['train']:
        x,t,c,_,_=data[k]
        z=g.pm.predict(nets,x)[0]
        if c is None:
            normal.extend(z.tolist())
        else:
            early.extend(z[(c-t)>4.2].tolist())
    return dict(normal=max(normal),strict=max(normal+early))


def run():
    torch.set_num_threads(1)
    parent=g.run.OUT
    hashes=g.run.read(parent/'frozen.json')
    write_json(OUT/'protocol.json',dict(code=sha256(__file__),parent=sha256(g.__file__),weights=hashes,
        primary='normal',sensitivity='strict includes training lead over 4.2s',posthoc=True))
    data=g.f.inputs()
    heads=[]
    for i in range(5):
        path=parent/f'fold{i}.pt'
        if sha256(path)!=hashes[path.name]:
            raise ValueError('Weight drift')
        state=torch.load(path,map_location='cpu',weights_only=True)
        nets=[]
        for params in state['models']:
            net=g.pm.network()
            net.load_state_dict(params)
            nets.append(net.eval())
        heads.append((nets,thresholds(nets,state,data),set(state['train']+state['dev'])))
    write_json(OUT/'levels.json',[s for _,s,_ in heads])
    rows=g.run.read(parent/'events.json')
    for r in rows:
        nets,levels,excluded=heads[r['fold']]
        k=r['key']
        if k in excluded:
            raise ValueError('Overlap')
        x,t,c,_,idx=data[k]
        with np.load(g.run.m.fc.ROOT/(k+'.npz')) as z:
            lookup=dict(zip(z['idx'].tolist(),z['segment'].tolist(),strict=True))
        seg=[lookup[j] for j in idx]
        for mode,level in levels.items():
            w=g.check(x,t,seg,nets,level)['both']
            r[mode]=w
            r[mode+'_guard']=g.trial.rec.merge(w,r['motion_only_guard'])
    table=g.trial.rec.evaluate(rows,['normal','strict','normal_guard','strict_guard'])
    write_json(OUT/'results.json',dict(rows=rows,results=table))
    print(table)


if __name__=='__main__':
    run()
