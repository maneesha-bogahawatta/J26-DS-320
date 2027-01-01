"""Condition on archived shifted first proposals. Recompute the support stream."""
from types import SimpleNamespace
from collections import deque,Counter
import torch
import cv2
import numpy as np
from src import phase_player as pp,sampling_phase as sp
from src.foundation_io import write_csv,write_json,sha256

OUT=pp.pc.OUT
read=pp.pc.cc.read


def check(r,first,model,mean,std):
    path=r['video']
    if sha256(path)!=r['digest']:
        raise ValueError('Changed source')
    ck=pp.vm.am.mc.DEST/f"fold{r['fold']}.pt"
    if sha256(ck)!=r['actor']:
        raise ValueError('Changed checkpoint')
    state=torch.load(ck,map_location='cpu',weights_only=True)
    if r['key'] in state['refs']['train']+state['dev']:
        raise ValueError('Training overlap')
    offset=pp.Offset(SimpleNamespace(vision=model,mean=mean,std=std,a=state))
    decision=pp.Decision()
    guard=pp.vm.mon.SceneChangeGuard()
    class Ring:
        def __init__(self):
            self.q=deque()
        def add(self,i,fps,frame):
            self.q.append((i/fps,frame))
            while i/fps-self.q[0][0]>.6:
                self.q.popleft()
    ring=Ring()
    seen=False
    for t,scene,frame in sp.shifted(path,ring):
        if t>=r['contact']:
            break
        guard.update(frame)
        u,image=next(x for x in reversed(ring.q) if x[0]<=t-.2+1e-9)
        row=offset.step(u,image)
        seen|=t==first
        if decision.step(t,(scene,guard.cuts,row['scene']),t==first,pp.pc.support(row)):
            return t,'immediate' if t==first else 'deferred'
        if t-first>5:
            return None,'unresolved'
    if not seen:
        raise ValueError('Missing archived proposal')
    return None,'expired_at_contact'


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model=pp.vm.am.sf.session('vision')
    cfg=read(pp.vm.am.sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+a],dtype=np.float32) for a in ('mean','std')]
    plan=read(sp.OUT/'plan.json')
    if plan['script']!=sha256(sp.__file__):
        raise ValueError('Changed shifted schedule')
    rows=[]
    for r in plan['records']:
        trace=read(sp.OUT/(r['key']+'.json'))
        first=trace[-1]['t'] if trace[-1]['warning'] else None
        alarm,reason=(None,'silent') if first is None else check(r,first,model,mean,std)
        status=sp.study.prior.classify(r['contact'],alarm) if reason!='unresolved' else reason
        rows.append(dict(key=r['key'],first=first,alarm=alarm,reason=reason,status=status))
        print(r['key'],reason,status,flush=True)
    write_csv(OUT/'stress.csv',rows)
    write_json(OUT/'stress.json',dict(counts=dict(Counter(x['status'] for x in rows)),code=sha256(__file__)))


if __name__=='__main__':
    run()
