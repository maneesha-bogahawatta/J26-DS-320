"""Replay alarms on separate UCF prefixes without changing the prompt checks."""
import os
import time
import numpy as np
import torch
import cv2
from src import proposal_tiles as tile
from src.foundation_io import write_json,sha256
g=tile.gate
ext=g.u.pt.ext
read=g.read


def run():
    os.environ['YOLO_CONFIG_DIR']=str(tile.OUT.resolve()/'settings')
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_AUTOINSTALL']='false'
    from ultralytics import YOLO
    model=YOLO(str(tile.WEIGHT))
    model.fuse(verbose=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    root=tile.OUT/'external'
    if (root/'results.json').exists():
        root=root/f'repeat_{time.time_ns()}'
    plan=read(tile.OUT/'plan.json')
    if (sha256(tile.WEIGHT)!=plan['weights'] or sha256(tile.__file__)!=plan['code']
        or sha256(g.__file__)!=read(g.OUT/'protocol.json')['script']):
        raise ValueError('Gate drift')
    report=read(g.j.OUT/'report.json')['external']
    refs={r['key']:r['alarms'] for r in report if r['name']=='redid'}
    axes=torch.tensor(read(g.OUT/'axes.json'),dtype=torch.double)
    hashes={r['key']:r['hash'] for r in read(ext.OUT/'results.json')}
    out=[]
    for r in read(ext.OUT/'plan.json')['rows']:
        k=r['key']
        source=ext.a.ROOT/(k+'.mp4')
        path=ext.OUT/(k+'.npz')
        if sha256(source)!=r['digest'] or sha256(path)!=hashes[k]:
            raise ValueError('Source mismatch')
        with np.load(path) as z:
            t=(z['ids']/r['fps']).tolist()
            obs=[np.empty((0,56)) for _ in t]
            if max(t)>=r['onset']:
                raise ValueError('Clock')
            # Only language votes are used here. The pose stage uses new detections.
            check=g.signals(obs,z['segments'],t,torch.from_numpy(z['x']),axes)
            for stamp in refs[k]:
                idx=t.index(stamp)
                if idx<1:
                    raise ValueError('Missing prior frame')
                item=dict(key=k,t=stamp,lead=r['onset']-stamp,votes=check[stamp]['votes'],
                          language=check[stamp]['language'],rising=check[stamp]['rising'],accepted=False)
                if item['language']:
                    ids=z['ids'][idx-1:idx+1]
                    frames=list(g.u.rec.m.fc.view.frames(source,ids))
                    if [j for j,_ in frames]!=ids.tolist():
                        raise ValueError('Frame mismatch')
                    start=time.perf_counter()
                    boxes=[tile.collect(frame,model) for _,frame in frames]
                    item['seconds']=time.perf_counter()-start
                    item.update(tile.evidence(boxes,t[idx-1:idx+1],z['segments'][idx-1:idx+1]))
                    item['accepted']=item['linked']
                out.append(item)
    write_json(root/'results.json',dict(alarms=out,script=sha256(__file__),source=sha256(g.j.OUT/'report.json')))
    print(out)


if __name__=='__main__':
    run()
