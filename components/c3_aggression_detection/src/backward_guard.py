"""Exploratory causal motion confirmation at the winning spatial cell."""
import numpy as np
import torch
from src import backward_trial as run
from src.foundation_io import sha256,write_json

trial,pm,f=run.trial,run.pm,run.f
OUT=run.OUT/'confirmation'


def flags(x,t,seg,loc):
    h=trial.rec.History()
    result=[]
    for sample,time,scene,(i,j) in zip(x,t,seg,loc.tolist(),strict=True):
        tile=sample[:,j:j+12,i:i+12]
        item=h.step(float(time),int(scene),tile)
        result.append(item['novel'])
    return torch.tensor(result,dtype=torch.bool)


def check(x,t,seg,nets,level):
    z,loc=pm.predict(nets,x)
    novel=flags(x,t,seg,loc)
    keep=z>level
    order=torch.zeros_like(keep)
    if keep.any():
        q=x[keep]
        rev=q.reshape(-1,3,3,18,32).flip(1).reshape_as(q)
        static=q[:,-3:].repeat(1,3,1,1)
        order[keep]=(pm.predict(nets,rev)[0]<=0)&(pm.predict(nets,static)[0]<=0)
    def times(mask):
        return trial.rec.merge(t[mask].tolist())
    return dict(novel=times(keep&novel),ordered=times(keep&order),both=times(keep&order&novel))


def main():
    torch.set_num_threads(1)
    parent=run.OUT
    hashes=run.read(parent/'frozen.json')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),models=hashes,primary='both',
        reference='motion_only_guard',same_branch_cooldown=5,posthoc=True))
    rows=run.read(parent/'events.json')
    data=f.inputs()
    scenes={}
    for k in {r['key'] for r in rows}:
        with np.load(run.m.fc.ROOT/(k+'.npz')) as z:
            lookup=dict(zip(z['idx'].tolist(),z['segment'].tolist(),strict=True))
            scenes[k]=[lookup[j] for j in data[k][-1]]
    for i in range(5):
        path=parent/f'fold{i}.pt'
        if sha256(path)!=hashes[path.name]:
            raise ValueError('Source drift')
        state=torch.load(path,map_location='cpu',weights_only=True)
        nets=[]
        for weights in state['models']:
            net=pm.network()
            net.load_state_dict(weights)
            nets.append(net.eval())
        for r in rows:
            if r['fold']!=i:
                continue
            k=r['key']
            if k in state['train']+state['dev']:
                raise ValueError('Contamination')
            x,t,c,_,_=data[k]
            out=check(x,t,scenes[k],nets,state['level'])
            for mode,w in out.items():
                r[mode]=w
                r[mode+'_guard']=trial.rec.merge(w,r['motion_only_guard'])
    results=trial.rec.evaluate(rows,['motion_only_guard','novel','ordered','both','novel_guard','ordered_guard','both_guard'])
    write_json(OUT/'results.json',dict(rows=rows,results=results))
    for r in results:
        print(r['model'],r['timely'],r['premature'],r['mean'],r['counts'])


if __name__=='__main__':
    main()
