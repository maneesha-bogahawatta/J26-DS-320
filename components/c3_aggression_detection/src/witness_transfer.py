"""Frozen branch replay on UCF prefixes and long UBI normal recordings."""
from collections import Counter
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from src import witness_agreement as a,witness_flow as flow
from src.foundation_io import sha256,write_json

OUT=a.OUT/'transfer'
read,w,g,s=a.read,a.w,a.g,a.s
MODES=('both','spatial',*a.MODES,'mirror')


def language(encoder,axis,frame,xy):
    def project(crop):
        x=w.pc.cp.vm.am.encode(crop,*encoder)
        return F.normalize(torch.from_numpy(x).double(),dim=0)@axis.T
    patches=[w.focus(frame,c,0) for c in (xy,s.opposite(xy))]
    def compare(images):
        q,b=map(project,images)
        return bool(((q>0)&(q>b)).sum()>=3)
    original=compare(patches)
    return original,original and compare([cv2.flip(im,1) for im in patches])


def propose(source,nets,level,hashes):
    key=source['key']
    path=flow.OUT/(key+'.npz')
    if sha256(path)!=hashes[key]:
        raise ValueError('Flow changed')
    t=torch.tensor(source['times'],dtype=torch.double)
    with np.load(path) as z:
        v,valid,seg=[torch.from_numpy(z[k]) for k in ('v','valid','segment')]
        if str(z['digest'])!=source['digest'] or len(t)!=len(v):
            raise ValueError('Source mismatch')
        ids,_,_=g.run.m.regions(v,valid,seg,t)
        frames=z['idx'][ids.numpy()]
    x=g.pm.windows(v,ids)
    times=t[ids]
    alerts=g.check(x,times,seg[ids].tolist(),nets,level)['both']
    proposals=[]
    for stamp in alerts:
        j=times.tolist().index(stamp)
        sample=x[j]
        score,xy=g.pm.predict(nets,sample[None])
        if float(score[0])<=level:
            raise ValueError('Score drift')
        proposals.append(dict(t=stamp,index=int(frames[j]),xy=xy[0].tolist(),**a.evidence(nets,sample)))
    return proposals


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    plan=read(flow.OUT/'plan.json')
    if plan['script']!=sha256(flow.__file__) or plan['flow']!=sha256(flow.fc.__file__):
        raise ValueError('Input drift')
    hashes=read(flow.OUT/'hashes.json')
    archive=read(flow.lc.OUT/'summary.json')
    old={r['key']:r for r in archive['rows']}
    short={r['key']:r for r in read(flow.u.OUT/'guard/report.json')}
    nets,level,blocked=a.load(0)
    write_json(OUT/'plan.json',dict(script=sha256(__file__),primary='joint',secondary='mirror',
        proposal=sha256(g.__file__),agreement=sha256(a.__file__),cohort=sha256(flow.OUT/'plan.json'),
        controls=sha256(flow.lc.OUT/'summary.json'),fold=0,posthoc=True))
    axis=torch.tensor(read(w.tiles.gate.OUT/'axes.json'),dtype=torch.double)
    encoder=None
    rows=[]
    for r in plan['rows']:
        k=r['key']
        if k in blocked or sha256(r['video'])!=r['digest']:
            raise ValueError('Overlap or source change')
        if r['contact'] is None:
            if old[k]['seconds']!=r['seconds'] or old[k]['combined']:
                raise ValueError('Expected silent controls')
        elif short[k]['first'] is not None or short[k]['proxy']!=r['contact'] or short[k]['digest']!=r['digest']:
            raise ValueError('Expected silent UCF replay')
        target=OUT/(k+'.json')
        if not target.exists():
            items=propose(r,nets,level,hashes)
            if items:
                if encoder is None:
                    encoder=w.pc.vision()
                for (index,frame),q in zip(flow.fc.view.frames(r['video'],[p['index'] for p in items]),items,strict=True):
                    if index!=q['index']:
                        raise ValueError('Wrong frame')
                    spatial,flipped=language(encoder,axis,frame,q['xy'])
                    q['spatial']=spatial
                    q['mirror']=flipped and q['joint']
            write_json(target,dict(key=k,flow=hashes[k],items=items))
        obj=read(target)
        if obj['flow']!=hashes[k]:
            raise ValueError('Cache mismatch')
        row=dict(key=k,onset=r['contact'])
        for mode in MODES:
            row[mode]=[v['t'] for v in obj['items'] if mode=='both' or v['spatial'] and v[mode]]
        rows.append(row)
        print(k,len(row['both']),len(row['joint']),flush=True)
    summary={}
    for mode in MODES:
        status=Counter(flow.u.study.classify(r['onset']-r[mode][0] if r[mode] else None)
                       for r in rows if r['onset'] is not None)
        alarms=sum(len(r[mode]) for r in rows if r['onset'] is None)
        summary[mode]=dict(ucf=dict(status),alarms=alarms,rate=alarms/archive['hours'])
    write_json(OUT/'report.json',dict(rows=rows,summary=summary,hours=archive['hours']))
    print(summary)


if __name__=='__main__':
    run()
