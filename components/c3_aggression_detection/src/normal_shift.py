"""Apply frozen normal-motion heads to the first shifted proposal only."""
from pathlib import Path
import csv
import torch
import cv2
from src import normal_contrast as n, phase_controls as pc
from src.foundation_io import sha256,write_csv,write_json

OUT=n.OUT/'shift'
ROOT=Path('outputs/phase_shift_20261225')
read=pc.read


def prefix(source,trace,t,encoder,state):
    times=[x['t'] for x in trace]
    j=times.index(t)
    fps=source['fps']
    start=max(0,round((t-4)*fps))
    sample=trace[max(0,j-7):j+1]
    cap=cv2.VideoCapture(source['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if start and (not cap.set(1,start) or abs(cap.get(1)-start)>.01):
        raise ValueError('Seek')
    if sha256(source['path'])!=source['digest']:
        raise ValueError('Media drift')
    pos=start
    monitor=pc.cp.vm.am.Monitor(state)
    guard=pc.fc.SceneChangeGuard()
    frames=[]
    prior=0
    for row in sample:
        frame=round(row['t']*fps)
        if abs(frame/fps-row['t'])>1e-7 or frame>round(t*fps):
            raise ValueError('Wrong frame')
        while pos<frame:
            if not cap.grab():
                raise ValueError('Short decode')
            pos+=1
        ok,img=cap.read()
        if not ok:
            raise ValueError('Frame decode')
        pos+=1
        guard.update(img)
        prior=row.get('scene',guard.cuts)
        x=torch.from_numpy(pc.cp.vm.am.encode(img,*encoder))
        frames.append(x)
        obs=monitor.update(row['t'],x,prior)
    cap.release()
    if abs(obs['motion_margin']-sample[-1]['margin'])>1e-6:
        raise ValueError('Cannot reproduce motion query '+source['path'])
    return n.inputs(torch.stack(list(monitor.history)))[-1]


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models=[pc.states(i)[0] for i in range(5)]
    heads=[read(n.OUT/f'fold{i}.json') for i in range(5)]
    encoder=pc.vision()
    sources={r['key']:r for r in read(ROOT/'plan.json')['records']}
    with (pc.pp.pc.OUT/'stress.csv').open() as f:
        fights=list(csv.DictReader(f))
    controls=read(pc.OUT/'alarms/events.json')
    mapping={r['key']:r for r in read(pc.OUT/'plan.json')['rows']}
    if len(fights)!=26 or len(controls)!=68:
        raise ValueError('Population')
    events=[]
    for r in fights+controls:
        k=r['key']
        if k in sources:
            if r['reason']=='unresolved':
                raise ValueError('Unresolved shift')
            if not r['alarm']:
                continue
            src=sources[k]
            trace=read(ROOT/(k+'.json'))
            cap=cv2.VideoCapture(src['video'])
            source=dict(src,path=src['video'],fps=cap.get(5))
            cap.release()
            t=float(r['first'])
            lead=src['contact']-float(r['alarm'])
        else:
            if not r['delayed']:
                continue
            if len(r['delayed'])!=1:
                raise ValueError('Unexpected repetition')
            source=mapping[k]
            trace=read(pc.OUT/(k+'.json'))
            t=r['shifted'][0]
            lead=None
        i=source['fold']
        if k in heads[i]['train']:
            raise ValueError('Training record')
        q=prefix(source,trace,t,encoder,models[i])
        row=dict(key=k,fold=i,proposal=t,lead=lead)
        for mode,h in heads[i]['heads'].items():
            row[mode]=float(q@torch.tensor(h['w'],dtype=q.dtype)-h['b'])
        events.append(row)
        print(k,row['expanded'],flush=True)
    write_csv(OUT/'scores.csv',events)
    stats={}
    for name in n.MODES:
        kept=[e for e in events if e[name]>0]
        stats[name]=dict(timely=sum(e['lead'] is not None and 1<=e['lead']<=3 for e in kept),
                         alarms=sum(e['lead'] is None for e in kept))
    print(stats)
    write_json(OUT/'summary.json',dict(code=sha256(__file__),stats=stats))


if __name__=='__main__':
    run()
