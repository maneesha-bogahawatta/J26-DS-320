"""One unused 80 s validation negative per group, fold 0, CLIP branches only."""
import cv2
import torch
import numpy as np
from src import delivery_contrast as trial, entry_veto as veto
from src.foundation_io import sha256,write_json

d = trial.d
OUT = d.OUT/'controls80'


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cfg = d.read(d.BASE/'paced/control_plan.json')
    ids = set(cfg['eligible'])-{cfg['row']['video_id']}
    ctl = d.mem.tr.ind.ec.ctl
    rows = [r for r in ctl.available() if r['video_id'] in ids]
    ck = [d.OUT/'fold0.pt',d.OUT/'crossing/fold0.pt',trial.ROOT/'fold0.pt',d.extra.mc.DEST/'fold0.pt']
    prob,cross,white,actor = [torch.load(p,weights_only=True) for p in ck]
    used=set(actor['refs']['train']+actor['dev']+[r['key'] for r in d.read(d.OUT/'results.json')])
    used.add(cfg['row']['video_id'])
    groups={r['leakage_group'] for r in ctl.cpu.p.load_locked(ctl.cpu.p.LOCKED) if r['video_id'] in used}
    if len(rows)!=4 or len({r['group'] for r in rows}-groups)!=3 or ids&used:
        raise ValueError('Roster drift')
    selected={}
    for row in rows:
        selected.setdefault(row['group'],row)
    rows=list(selected.values())
    for state in (prob,cross,white):
        if ids&set(state['train']+state['dev']):
            raise ValueError('Leak')
    write_json(OUT/'plan.json',dict(rows=rows,fold=0,checkpoints=[sha256(p) for p in ck],
        code=sha256(__file__),weak_only=True,fit=False))
    sf=d.extra.sf
    conf=d.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(conf['image_'+k],dtype=np.float32) for k in ('mean','std')]
    vision=sf.session('vision')
    result=[]
    detector=None
    for r in rows:
        k=r['video_id']
        p=OUT/(k+'.npz')
        if sha256(r['video'])!=r['content_sha256'] or r['duration']!=80:
            raise ValueError('Source drift')
        if not p.exists():
            x,idx,fps=sf.extract(dict(key=k,video=r['video'],digest=r['content_sha256'],
                                times=np.arange(0.,80.,.4).tolist()),vision,mean,std)
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez(f,x=x,idx=idx,fps=fps)
            p.with_suffix('.tmp').replace(p)
        with np.load(p,allow_pickle=False) as z:
            x=torch.from_numpy(z['x'])
            times=(z['idx']/z['fps']).tolist()
            rec=[dict(source_frame_number=int(n),t_s=t) for n,t in zip(z['idx'],times,strict=True)]
        if len(x)!=200 or len(times)!=200:
            raise ValueError('Incomplete')
        alarms={}
        for name,state in [('prob',prob),('cross',cross)]:
            feats=d.features(x,state['directions'])
            for label,m in state['models'].items():
                alarms[name+'_'+label]=d.alarms(times,d.score(feats,m).tolist(),m['level'])
        scores=trial.change(x)@white['axes']
        for i,name in enumerate(('prior','timed','white')):
            alarms[name]=d.alarms(times,scores[:,i].tolist(),white['level'][i].item())
        monitor=d.extra.am.Monitor(actor)
        proposals=[t for t,v in zip(times,x,strict=True) if monitor.update(t,v)['warning']]
        info=[]
        if proposals:
            if detector is None:
                detector=d.extra.det.detector()
            gate=d.mem.Memory()
            transitions=[]
            for t,c,b,_ in d.mem.tr.fresh(dict(**r,records=rec),proposals,detector):
                if gate.step(t,c,b,False,t in proposals):
                    transitions.append(t)
            traces=veto.b.extract(r['video'],r['content_sha256'],0.,transitions)
            info=[dict(t=t,transition=True,series=z,stats=veto.b.evidence(z)) for t,z in traces.items()]
        alarms['actor']=proposals
        alarms['actor_veto']=veto.replay(info)
        result.append(dict(key=k,alarms=alarms,info=info,features=sha256(p)))
        print(k,{m:len(v) for m,v in alarms.items()},flush=True)
    write_json(OUT/'result.json',dict(rows=result,seconds=sum(r['duration'] for r in rows)))


if __name__=='__main__':
    run()
