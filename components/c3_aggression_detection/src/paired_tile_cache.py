"""Reconstruct missing half-tick motion crops without using a model decision as a label."""
from pathlib import Path
import io
import torch
import cv2
from src import shifted_recurrence as h
from src.foundation_io import write_json,write_new,sha256

m=h.s.old.m
OUT=Path('outputs/paired_tiles_20261226')
read=h.read


def extract(r,times):
    path=r['video']
    if sha256(path)!=r['digest']:
        raise ValueError('Video drift')
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(5)
    cap.release()
    wanted={round(t*fps) for t in times}
    lag=round(.125*fps)
    if len(wanted)!=len(times) or min(wanted)<lag:
        raise ValueError('Clock')
    flow=h.s.tile.Stream()
    history=h.s.rec.History()
    ids=sorted({i for n in wanted for i in range(n-lag,n+1)})
    tiles=[]
    stamps=[]
    seen=[]
    novel=[]
    for i,frame in m.fc.view.frames(path,ids):
        flow.observe(i,fps,frame)
        if i not in wanted:
            continue
        sample=flow.step(i)
        t=i/fps
        seen.append(t)
        record=history.step(t,flow.guard.cuts,sample[0][0] if sample else None)
        if sample:
            tiles.append(sample[0])
            stamps.append(t)
            novel.append(record['novel'])
    if len(seen)!=len(times) or any(abs(a-b)>1e-6 for a,b in zip(seen,times)):
        raise ValueError('Time mismatch')
    return dict(x=torch.cat(tiles) if tiles else torch.empty(0,9,12,12),times=stamps,novel=novel,
                digest=r['digest'],ticks=len(times))


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sources=m.fc.sources()
    records=read(h.OUT/'plan.json')['roster']
    held={r['key'] for r in records}
    train=set()
    for i in range(5):
        _,f,_=h.pc.states(i)
        train.update(f['train']+f['dev'])
    locked=h.pc.cp.vm.mon.ec.ctl.cpu.p
    banned={r['content_sha256'] for r in locked.load_locked(locked.LOCKED) if r['split']=='test'}
    keys=sorted(held|train,key=lambda k:(k not in train,k))
    write_json(OUT/'plan.json',dict(keys=keys,code=sha256(__file__),stream=sha256(h.s.tile.__file__),
        half=sha256(h.OUT/'plan.json'),policy=sha256(h.s.rec.__file__)))
    hashes={}
    for j,k in enumerate(keys,1):
        r=sources[k]
        if r['digest'] in banned:
            raise ValueError('Locked source')
        if k in held:
            archive=read(h.OUT/(k+'.json'))
            if archive['digest']!=r['digest']:
                raise ValueError('Wrong source')
            times=[v['t'] for v in archive['trace']]
        else:
            if r['label']['contact_s'] is not None:
                raise ValueError('Unexpected positive')
            cap=cv2.VideoCapture(str(r['video']))
            fps=cap.get(5)
            cap.release()
            times=[round((t+.2)*fps)/fps for t in r['times'] if t+.2<r['end']]
        path=OUT/(k+'.pt')
        if not path.exists():
            data=extract(r,times)
            buf=io.BytesIO()
            torch.save(data,buf)
            write_new(path,buf.getvalue())
        obj=torch.load(path,map_location='cpu',weights_only=True)
        if obj['digest']!=r['digest'] or obj['ticks']!=len(times):
            raise ValueError('Cache mismatch')
        if k in held and obj['times']!=[v['t'] for v in archive['trace'] if v['score'] is not None]:
            raise ValueError('Validity mismatch '+k)
        hashes[k]=sha256(path)
        if j%5==0 or j==len(keys):
            print(j,len(keys),k,flush=True)
    write_json(OUT/'hashes.json',hashes)


if __name__=='__main__':
    run()
