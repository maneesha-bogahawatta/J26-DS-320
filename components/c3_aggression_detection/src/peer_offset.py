"""Frozen veto sensitivity to starting the sampler 200 ms later."""
import cv2
import torch
from src import peer_filter as pf, half_tick_audit as audit
from src.foundation_io import write_json,sha256

h,pt,read=audit.h,pf.pt,pf.read
fc=pt.rec.m.fc
OUT=pf.OUT/'offset'


def sparse(r,times,encoder):
    path=r['video']
    if sha256(path)!=r['digest']:
        raise ValueError('Video mismatch')
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(5)
    cap.release()
    ids=[round(t*fps) for t in times]
    lag=round(.125*fps)
    guard=fc.SceneChangeGuard()
    scene=[]
    codes=[]
    for j,im in fc.view.frames(path,set(ids)|{j-lag for j in ids[1:]}):
        guard.update(cv2.resize(im,fc.SIZE,interpolation=cv2.INTER_AREA))
        if j in ids:
            codes.append(torch.from_numpy(h.pc.cp.vm.am.encode(im,*encoder)))
            scene.append(guard.cuts)
    if len(codes)!=len(times):
        raise ValueError('Coverage')
    return pt.tr.features(torch.stack(codes),scene,times)


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows=read(h.OUT/'results.json')
    models=read(pf.OUT/'plan.json')
    levels={(r['fold'],r['model']):r['level'] for r in read(pf.OUT/'report.json')['levels']}
    sources=fc.sources()
    encoder=h.pc.vision()
    write_json(OUT/'plan.json',dict(code=sha256(__file__),filter=sha256(pf.OUT/'report.json'),
        rows=sha256(h.OUT/'results.json'),modes=pt.MODES,shift=.2))
    for row in rows:
        k,i=row['key'],row['fold']
        for n in pt.MODES:
            row[n]=[]
        if not row['shifted']:
            continue
        source=sources[k]
        trace=read(h.OUT/(k+'.json'))
        file=pt.OUT/f'fold{i}.json'
        if trace['digest']!=source['digest'] or sha256(file)!=models['folds'][i]:
            raise ValueError('Provenance')
        state=read(file)
        if k in state['train']+state['dev']:
            raise ValueError('Source overlap')
        proto={p:torch.tensor(x,dtype=torch.double) for p,x in state['prototypes'].items()}
        ticks=[x['t'] for x in trace['trace']]
        for t in row['shifted']:
            j=ticks.index(t)
            times=ticks[max(0,j-23):j+1]
            if row['contact'] is not None and t>=row['contact']:
                raise ValueError('Late input')
            x,v=pf.pw.features(sparse(source,times,encoder),proto)
            for n in pt.MODES:
                score=pf.pw.scores(x,v,torch.tensor(state['weights'][n],dtype=torch.double))[-1]
                if score>=levels[i,n]:
                    row[n].append(t)
    report=[audit.summarize(rows,n,0) for n in ['shifted',*pt.MODES]]
    write_json(OUT/'report.json',dict(summary=report,events=rows))
    print(report)


if __name__=='__main__':
    run()
