"""Verify an observation-only filter against raw frames for every proposed warning."""
import csv
import torch
import cv2
from src import precursor_support as ps, field_cache as fc, fast_controls as ctrl
from src.foundation_io import write_json,sha256

det=ps.tr.ind.ec.det
read=ps.read


def confirm(source,times,alerts,model):
    if not alerts:
        return []
    if sha256(source['video'])!=source['digest']:
        raise ValueError('Changed source')
    cap=cv2.VideoCapture(str(source['video']))
    fps=cap.get(5)
    cap.release()
    ticks=[t for t in times if t<=max(alerts)]
    indices=det.sf.frame_numbers(ticks,fps)
    obs=dict(zip(indices,ticks,strict=True))
    guard=fc.SceneChangeGuard()
    state=ps.History()
    audit=[]
    for n,frame in fc.view.frames(source['video'],indices):
        t=obs[n]
        guard.update(frame)
        if not any(0<=a-t<=2.00000001 for a in alerts):
            continue
        boxes=det.observe(model,frame)
        x=state.step(t,guard.cuts,boxes,frame.shape[0])
        if t in alerts:
            audit.append(dict(t=t,counts=[int(q[2]) for q in state.q],keep=x is not None))
    if [r['t'] for r in audit]!=alerts:
        raise ValueError('Clock mismatch')
    return audit


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model=det.detector()
    sources=fc.sources()
    results=[]
    for r in read(ps.ROOT/'results.json'):
        if not r['fast_watch']:
            continue
        k=r['key']
        raw=confirm(sources[k],sources[k]['times'],r['fast_watch'],model)
        if [x['t'] for x in raw if x['keep']]!=r['visible']:
            raise ValueError('Mismatch '+k)
        results.append(dict(key=k,cohort=r['cohort'],checks=raw))
    plan=read(ctrl.root/'plan.json')
    for r in plan['rows']:
        k=r['video_id']
        folder=ctrl.root/k
        stats=ctrl.audit(r,folder,plan)
        if not stats['alarms']:
            continue
        with (folder/'timeline.csv').open(encoding='utf-8-sig') as f:
            times=[float(x['t']) for x in csv.DictReader(f)]
        raw=confirm(dict(video=r['video'],digest=r['content_sha256']),times,stats['alarms'],model)
        results.append(dict(key=k,cohort='additional',checks=raw))
    write_json(ps.ROOT/'audit.json',dict(rows=results,code=sha256(__file__),detector=det.SHA))
    for r in results:
        print(r['key'],[(x['counts'],x['keep']) for x in r['checks']])


if __name__=='__main__':
    main()
