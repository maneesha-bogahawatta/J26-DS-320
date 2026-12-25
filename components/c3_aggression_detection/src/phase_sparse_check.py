"""Compare sparse gate execution with all cached pose observations, primary clock."""
import numpy as np
from src import phase_control_gate as gate
from src.foundation_io import sha256,write_json

cc=gate.cp.cc
read=cc.read


def run():
    sources=read(cc.ROOT/'results.json')
    inputs={r['key']:r for r in read(cc.trial.veto.b.ROOT/'records.json')}
    watch={r['key']:r['watch'] for r in read(cc.trial.sa.ps.u.ROOT/'results.json')}
    signals={r['key']:r['signals'] for r in read(cc.fusion.ROOT/'events.json')}
    extra={r['key'] for r in sources if r['cohort']=='extra'}
    counts=dict(sources=0,ticks=0,needed=0,proposals=0)
    for r in sources:
        if r['cohort'] not in ('main','extra','fight','fresh'):
            continue
        k=r['key']
        if r['cohort']=='fresh':
            folder=cc.ROOT/'restarts/pose'
            path=folder/(k+'.npz')
            if sha256(path)!=read(folder/'hashes.json')[k]:
                raise ValueError(k)
            with np.load(path) as z:
                times,cuts,off,obs=z['times'],z['segment'],z['offsets'],z['observed']
                frames=[(t,c,obs[a:b],0) for t,c,a,b in zip(times,cuts,off,off[1:])]
        else:
            frames=list(cc.om.em.tr.cached(k,extra))
        boxes={}
        seq=[]
        for j,((t,cut,b,_),signal) in enumerate(zip(frames,signals[k],strict=True)):
            if t!=signal[0]:
                raise ValueError('Clock drift '+k)
            boxes[j]=b
            seq.append(dict(t=t,cut=cut,actor=t in inputs[k]['actor'],watch=t in watch[k],
                            appearance=signal[3],margin=signal[4]))
        flow={item['t']:item['series'] for item in inputs[k]['info']}
        relevant=gate.needed(seq)
        all_result=gate.primary(seq,boxes,flow)
        sparse=gate.primary(seq,{j:boxes[j] for j in relevant},flow)
        if sparse!=all_result or sparse!=r['crowd']:
            raise ValueError((k,sparse,all_result,r['crowd']))
        counts['ticks']+=len(seq)
        counts['needed']+=len(relevant)
        counts['sources']+=1
        counts['proposals']+=len(sparse)
    print(counts)
    write_json(gate.OUT/'sparse_check.json',dict(counts=counts,code=sha256(__file__),gate=sha256(gate.__file__)))


if __name__=='__main__':
    run()
