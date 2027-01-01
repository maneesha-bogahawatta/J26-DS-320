"""Replay each frozen fold on exactly the same controls. No model selection."""
from pathlib import Path
import numpy as np
import cv2
import torch
from src import phase_control_gate as g, dyad_replay as dr
from src.foundation_io import sha256,write_json,write_csv

pc=g.pc
read=pc.read
cp=g.cp
OUT=Path('outputs/common_controls_20261225')


def load_pose(r,times):
    k=r['key']
    folder={'fresh':cp.cc.ROOT/'restarts/pose','extra':dr.OLD.extra.ROOT}.get(r['cohort'],dr.inp.det.OUT)
    path=folder/(k+'.npz')
    if sha256(path)!=read(folder/'hashes.json')[k]:
        raise ValueError('Changed pose')
    with np.load(path) as z:
        if str(z['digest'])!=r['digest'] or not np.array_equal(z['times'],times):
            raise ValueError('Clock or video mismatch '+k)
        off,obs=z['offsets'],z['observed']
        return z['segment'],{i:obs[a:b] for i,(a,b) in enumerate(zip(off,off[1:]))}


def prevent_overlap(r,models,sources,locked):
    if r['digest'] in locked:
        raise ValueError('Locked test')
    for a,f,_ in models:
        excluded=set(f['train']+f['dev'])|set(f['used'])|set(a['refs']['train']+a['dev'])
        if r['key'] in excluded or r['digest'] in {sources[k]['digest'] for k in excluded}:
            raise ValueError('Overlap '+r['key'])


def encode_offset(r,times,encoder):
    sf=cp.vm.am.sf
    ids=sf.frame_numbers([t-.2 for t in times[1:]],r['fps'])
    scene=pc.fc.SceneChangeGuard()
    for n,im in pc.fc.view.frames(r['path'],ids):
        scene.update(im)
        yield n/r['fps'],scene.cuts,torch.from_numpy(cp.vm.am.encode(im,*encoder))


def delayed(seq,events,offset,a):
    actor=cp.vm.am.Monitor(a)
    policy=pc.pp.Decision()
    alerts=[]
    for row,(t,seg,x) in zip(seq[1:],offset,strict=True):
        if not .19999<=row['t']-t<.25:
            raise ValueError('Offset')
        v=actor.update(t,x,seg)
        if policy.step(row['t'],(row['scene'],row['cut'],seg),row['t'] in events,
                       v['smoothed']>.5 and v['motion_margin']>0):
            alerts.append(row['t'])
    return alerts


def trial(r,features,models,encoder):
    x,times=features
    cuts,boxes=load_pose(r,times)
    k=r['key']
    file=pc.fc.ROOT/(k+'.npz')
    if sha256(file)!=read(pc.fc.ROOT/'hashes.json')[k]:
        raise ValueError('Scene hash')
    with np.load(file) as z:
        scenes=z['segment']
    seqs=[]
    candidates=set()
    for a,f,_ in models:
        m=cp.bm.Monitor(f,a)
        seq=[]
        for t,scene,cut,vec in zip(times,scenes,cuts,x,strict=True):
            v=m.step(t,vec,int(scene))
            if v['actor_warning']:
                candidates.add(t)
            seq.append(dict(t=t,scene=int(scene),cut=int(cut),actor=v['actor_warning'],watch=v['alarm'],
                            appearance=v['appearance'],margin=v['margin']))
        seqs.append(seq)
    motion=cp.vm.veto.b.extract(r['path'],r['digest'],r['start'],sorted(candidates))
    base=[g.primary(seq,boxes,motion) for seq in seqs]
    if base[r['fold']]!=r['original']:
        raise ValueError(('Assigned model mismatch',k,base[r['fold']],r['original']))
    offset=list(encode_offset(r,times,encoder)) if any(base) else []
    final=[delayed(seq,events,offset,m[0]) if events else []
           for seq,events,m in zip(seqs,base,models,strict=True)]
    if final[r['fold']]!=r['original']:
        raise ValueError('Delayed result changed '+k)
    return dict(key=k,seconds=r['seconds'],base=base,alerts=final)


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p=pc.OUT/'plan.json'
    plan=read(p)
    models=[pc.states(i) for i in range(5)]
    if [m[2] for m in models]!=plan['models']:
        raise ValueError('Model drift')
    sources=pc.fc.sources()
    lock=cp.vm.mon.ec.ctl.cpu.p
    locked={r['content_sha256'] for r in lock.load_locked(lock.LOCKED) if r['split']=='test'}
    for r in plan['rows']:
        prevent_overlap(r,models,sources,locked)
    d=pc.fc.d
    _,_,_,cache,_,_=d.dt.prepare()
    bank=d.backgrounds()
    for k,(c,_,x,_) in cache.items():
        bank[k]=(x,[v['t_s'] for v in c['records']])
    write_json(OUT/'plan.json',dict(code=sha256(__file__),controls=sha256(p),policy=sha256(pc.pp.__file__),
                  gate=sha256(g.__file__),training=False,clock='original',folds=5))
    encoder=pc.vision()
    results=[]
    for i,r in enumerate(plan['rows']):
        path=OUT/(r['key']+'.json')
        if sha256(r['path'])!=r['digest']:
            raise ValueError('Changed media')
        if not path.exists():
            item=trial(r,bank[r['key']],models,encoder)
            write_json(path,item)
            if any(item['base']) or i%10==9:
                print(i+1,item,flush=True)
        results.append(read(path))
    if len(results)!=68 or len(set(r['key'] for r in results))!=68:
        raise ValueError('Control count')
    table=[]
    for name,subset in [('all',results),('ubi',[r for r in results if r['key'].startswith('n_')])]:
        hours=sum(r['seconds'] for r in subset)/3600
        for i in range(5):
            n=sum(len(r['alerts'][i]) for r in subset)
            table.append(dict(group=name,fold=i,hours=hours,base=sum(len(r['base'][i]) for r in subset),alarms=n,rate=n/hours))
    write_csv(OUT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    run()
