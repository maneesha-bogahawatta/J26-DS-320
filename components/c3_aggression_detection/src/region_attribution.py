"""Post-prediction spatial audit. Never import into an alert policy."""
import math
import numpy as np
import torch
from src import region_witness as study
from src.foundation_io import sha256,write_json

g=study.g
read=study.read
OUT=study.OUT/'audit'


def masks(boxes):
    if len(boxes)!=3:
        raise ValueError('Three motion observations required')
    mask=torch.zeros(3,18,32,dtype=torch.bool)
    for j,rectangles in enumerate(boxes):
        for x,y,w,h in rectangles:
            if not all(math.isfinite(i) for i in (x,y,w,h)) or min(w,h)<=0:
                raise ValueError('Bad region')
            top=max(0,math.floor(y/20)-1)
            left=max(0,math.floor(x/20)-1)
            bottom=min(18,math.ceil((y+h)/20)+1)
            right=min(32,math.ceil((x+w)/20)+1)
            if bottom<=top or right<=left:
                raise ValueError('Off screen')
            mask[j,top:bottom,left:right]=True
    return mask.repeat_interleave(3,dim=0)


def measure(nets,x,boxes,level):
    mask=masks(boxes)
    if not mask.any():
        return None
    shifts=[0]+[j for j in range(1,32) if not (mask&mask.roll(j,2)).any()]
    batch=torch.stack([x]+[x.masked_fill(mask.roll(j,2),0.) for j in shifts])
    z,loc=g.pm.predict(nets,batch)
    return dict(base=float(z[0]),location=loc[0].tolist(),threshold=level,masked=float(z[1]),
                cells=int(mask.sum())//3,shifts=shifts[1:],controls=z[2:].tolist(),
                other_drops_as_large=int((z[2:]<=z[1]).sum()))


def main():
    torch.set_num_threads(1)
    frozen=g.run.OUT
    rows=read(study.BASE)['rows']
    positives={r['key']:r for r in rows if r['contact'] is not None}
    proposal=g.run.back.OUT/'provisional.json'
    estimates=read(proposal)
    results=[]
    evidence=read(study.OUT/'evidence.json')
    data=g.f.inputs()
    annotations=g.f.annotations(list(positives),data)
    for e in evidence:
        k=e['key']
        if k not in positives:
            continue
        r=positives[k]
        i=r['fold']
        path=frozen/f'fold{i}.pt'
        if sha256(path)!=read(frozen/'frozen.json')[path.name] or i!=e['fold']:
            raise ValueError('Model provenance')
        state=torch.load(path,weights_only=True,map_location='cpu')
        if k in state['train']+state['dev'] or k in state['used']:
            raise ValueError('Held source used')
        nets=[]
        for params in state['models']:
            net=g.pm.network()
            net.load_state_dict(params)
            nets.append(net.eval())
        x,t,c,_,idx=data[k]
        j=t.tolist().index(e['t'])
        if e['frame']!=int(idx[j]):
            raise ValueError('Timebase')
        lead=c-e['t']
        record=dict(key=k,t=e['t'],lead=lead,first=r['both'][0]==e['t'])
        if 1<=lead<=3:
            with np.load(g.run.m.fc.ROOT/(k+'.npz')) as z:
                end=z['idx'].tolist().index(e['frame'])
                keys={int(n):a for a,n in enumerate(idx)}
                ticks=[keys.get(int(n)) for n in z['idx'][end-2:end+1]]
            published=[annotations[k].get(a,[]) for a in ticks]
            inferred=[[v['rect'] for v in estimates.get(k,{}).get(str(a),[])] for a in ticks]
            for tag,boxes in [('published',published),('provisional',inferred)]:
                record[tag+'_counts']=list(map(len,boxes))
                record[tag+'_covered']=sum(g.f.ref.covers(e['xy'],box) for box in boxes[-1])
                diag=measure(nets,x[j],boxes,state['level'])
                if diag and (diag['location']!=e['xy'] or diag['base']<=state['level']):
                    raise ValueError('Mismatch to prediction')
                record[tag]=diag
        results.append(record)
    write_json(OUT/'report.json',dict(script=sha256(__file__),proposals=sha256(proposal),
        frozen=sha256(study.OUT/'evidence.json'),events=results))
    for v in results:
        if 1<=v['lead']<=3:
            print(v)


if __name__=='__main__':
    main()
