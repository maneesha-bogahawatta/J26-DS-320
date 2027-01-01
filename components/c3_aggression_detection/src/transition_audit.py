"""Diagnose signal availability before contact without selecting a new threshold."""
from src import transition_rescue as tr
from src.foundation_io import write_csv
import torch
import numpy as np


def run():
    torch.set_num_threads(1)
    rows=tr.read(tr.OUT/'events.json')
    _,_,bank,_=tr.fit.prepare()
    common=tr.fit.common
    sources=tr.pc.fc.sources()
    report=[]
    for r in rows:
        if not r.get('silent'):
            continue
        k=r['key']
        x,times=bank[k]
        cut,boxes=common.load_pose(dict(sources[k],cohort='fight'),times)
        with np.load(tr.pc.fc.ROOT/(k+'.npz')) as z:
            scenes=z['segment']
        actor,forecast,_=tr.pc.states(r['fold'])
        monitor=common.cp.bm.Monitor(forecast,actor)
        memory=common.cp.old.om.em.Memory()
        overlap=common.cp.old.om.Evidence()
        tick=[]
        for j,t in enumerate(times):
            v=monitor.step(t,x[j],int(scenes[j]))
            entry=memory.step(t,cut[j],boxes[j],False,v['actor_warning'])
            _,merged=overlap.step(t,cut[j],boxes[j])
            if 1<=r['contact']-t<=3:
                tick.append(dict(person=len(boxes[j])>=1,pair=len(boxes[j])>=2,
                        positive=v['appearance']>.5 and v['margin']>0,
                        actor=v['actor_warning'],watch=v['alarm'],
                        spatial=v['actor_warning'] and bool(entry or merged)))
        report.append(dict(key=k,ticks=len(tick),**{name:sum(bool(a[name]) for a in tick) for name in tick[0]}))
    if len(report)!=16:
        raise ValueError('Roster')
    write_csv(tr.OUT/'silent.csv',report)
    print({name:sum(a[name]>0 for a in report) for name in report[0] if name!='key'})


if __name__=='__main__':
    run()
