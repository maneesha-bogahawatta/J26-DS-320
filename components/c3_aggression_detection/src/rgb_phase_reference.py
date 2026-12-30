"""Causal replay of RGB summaries on reference and held clocks."""
import torch
import numpy as np
from src import rgb_phase_tail as tail, normal_contrast as n
from src.foundation_io import sha256,write_json

h,read=tail.h,tail.read
OUT=tail.OUT/'native'


def trace(a,k,bank,hashes):
    path=h.pc.fc.ROOT/(k+'.npz')
    if sha256(path)!=hashes[k]:
        raise ValueError('Field drift')
    codes,times=bank[k]
    with np.load(path) as z:
        cuts=z['segment']
    mon=h.s.vm.am.Monitor(a)
    rows=[]
    for t,b,s in zip(times,codes,cuts,strict=True):
        x=mon.update(t,b,int(s))
        rows.append(dict(t=t,appearance=x['smoothed'],margin=x['motion_margin']))
    return rows


def run():
    torch.set_num_threads(1)
    plan,_,bank,labels=n.fit.prepare()
    bank.update(n.fit.d.backgrounds())
    roster=read(h.OUT/'plan.json')['roster']
    states=[h.pc.states(i) for i in range(5)]
    hashes=read(h.pc.fc.ROOT/'hashes.json')
    sources=h.pc.fc.sources()
    write_json(OUT/'plan.json',dict(code=sha256(__file__),models=[v[2] for v in states],
                                   field=sha256(h.pc.fc.ROOT/'hashes.json'),base=sha256(h.OUT/'plan.json')))
    receipts={}
    for i,(a,f,weights) in enumerate(states):
        train,dev,held=n.fit.d.dt.partitions(plan,i)
        if train!=f['train'] or dev!=f['dev']:
            raise ValueError('Split drift')
        normals=[k for k in dev if labels[k] is None]
        data={k:trace(a,k,bank,hashes) for k in normals}
        out=OUT/f'dev{i}.json'
        write_json(out,data)
        receipts[out.name]=sha256(out)
        for r in roster:
            if r['fold']!=i:
                continue
            k=r['key']
            if k in train+dev or r['digest']!=sources[k]['digest'] or len(bank[k][1])!=len(sources[k]['times']):
                raise ValueError('Identity or split')
            if r.get('contact') is not None and (k not in held or max(bank[k][1])>=r['contact']):
                raise ValueError('Post-onset')
            if not np.allclose(bank[k][1],sources[k]['times'],rtol=0,atol=1e-7):
                raise ValueError('Timebase')
            out=OUT/(k+'.json')
            write_json(out,trace(a,k,bank,hashes))
            receipts[out.name]=sha256(out)
        print(i,len(normals),len(receipts),flush=True)
    write_json(OUT/'hashes.json',receipts)


if __name__=='__main__':
    run()
