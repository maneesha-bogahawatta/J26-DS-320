"""Source-blind tiled pose at gated proposals, evaluated on frame time."""
import os
import time
import cv2
import numpy as np
import torch
from src import interaction_prompt_gate as gate, caviar_tile_detection_screen as tiles
from src.foundation_io import read_csv,write_json,write_csv,sha256

OUT=gate.OUT/'tiles'
WEIGHT=gate.Path('weights/pose_candidates/yolo11s-pose.pt')
read=gate.read


def collect(image,model):
    height,width=image.shape[:2]
    regions=tiles.tile_origins(width,height)
    crops=[image[y:y+h,x:x+w] for x,y,w,h in regions]
    detections=[]
    results=model.predict(crops,classes=[0],imgsz=640,conf=.16,iou=.65,device='cpu',rect=True,verbose=False)
    for pred,(x,y,w,h) in zip(results,regions,strict=True):
        b=pred.boxes.data.cpu().numpy()[:,:5].copy()
        if not len(b):
            continue
        joints=pred.keypoints.data.cpu().numpy().copy()
        # Reject truncation on internal seams before global suppression.
        valid=((x==0)|(b[:,0]>1))&((y==0)|(b[:,1]>1))&((x+w==width)|(b[:,2]<w-1))&((y+h==height)|(b[:,3]<h-1))
        b[:,[0,2]]+=x
        b[:,[1,3]]+=y
        joints[:,:,:2]+=[x,y]
        detections.extend(np.column_stack([b,joints.reshape(len(b),51)])[valid])
    if not detections:
        return np.empty((0,56))
    rows=gate.df.eligible(np.stack(detections))
    keep=tiles.suppress_duplicates(rows[:,:4],rows[:,4],.45)
    return rows[keep]


def evidence(frames,t,scene):
    if len(t)!=2 or len(scene)!=2 or len(frames)!=2:
        raise ValueError('Two consecutive observations required')
    state=gate.df.Tracker()
    first=state.step(t[0],scene[0],frames[0])
    now=state.step(t[1],scene[1],frames[1])
    pairs=[]
    for pair,(z,n) in now['pairs'].items():
        if z[0]>.25:
            continue
        a,b=[now['boxes'][k] for k in pair]
        if tiles.iou(a[:4],b[:4])>.45:
            continue
        closing=bool(n and z[len(gate.df.STATIC)]>0)
        pairs.append((bool(n),closing))
    return dict(people=len(now['boxes']),near=bool(pairs),linked=any(p[0] for p in pairs),
                closing=any(p[1] for p in pairs))


def run():
    os.environ['YOLO_CONFIG_DIR']=str(OUT.resolve()/'settings')
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_AUTOINSTALL']='false'
    from ultralytics import YOLO
    model=YOLO(str(WEIGHT))
    model.fuse(verbose=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    source=gate.u.rec.m.fc.sources()
    controls={r['key']:r for r in read(gate.common.pc.OUT/'plan.json')['rows']}
    rows=read(gate.OUT/'events.json')
    targets=sorted({(r['key'],alarm) for r in rows for alarm in r['language']})
    write_json(OUT/'plan.json',dict(code=sha256(__file__),events=sha256(gate.OUT/'events.json'),
        weights=sha256(WEIGHT),targets=targets,primary='linked',exploratory=True))
    found={}
    for k in sorted({k for k,t in targets}):
        r=source[k]
        if sha256(r['video'])!=r['digest']:
            raise ValueError('Recording mismatch')
        cap=cv2.VideoCapture(str(r['video']))
        fps=cap.get(5)
        cap.release()
        context=controls.get(k,dict(key=k,digest=r['digest'],cohort='main'))
        scenes,_=gate.common.load_pose(context,r['times'])
        pairs={t:r['times'].index(t) for key,t in targets if key==k}
        if min(pairs.values())<1:
            raise ValueError('Missing history')
        idx=gate.u.rec.m.fc.d.extra.sf.frame_numbers(r['times'],fps)
        required={int(idx[p]) for j in pairs.values() for p in (j-1,j)}
        cache={}
        for frame,image in gate.u.rec.m.fc.view.frames(r['video'],required):
            path=OUT/'frames'/f'{k}_{frame}.json'
            if not path.exists():
                start=time.perf_counter()
                boxes=collect(image,model)
                elapsed=time.perf_counter()-start
                write_json(path,dict(digest=r['digest'],idx=frame,boxes=boxes.tolist(),elapsed=elapsed))
            item=read(path)
            if item['digest']!=r['digest'] or item['idx']!=frame:
                raise ValueError('Cache drift')
            cache[frame]=item
        for t,j in pairs.items():
            items=[cache[idx[p]] for p in (j-1,j)]
            frames=[np.asarray(item['boxes']).reshape(-1,56) for item in items]
            found[k,t]=dict(key=k,t=t,seconds=sum(x['elapsed'] for x in items),
                    **evidence(frames,r['times'][j-1:j+1],scenes[j-1:j+1]))
        print(k,len(found),flush=True)
    write_csv(OUT/'points.csv',list(found.values()))
    names=['tile_near','tile_linked','tile_closing']
    for r in rows:
        for n in names:
            r[n]=[t for t in r['language'] if found[r['key'],t][n[5:]]]
            r[n+'_union']=gate.u.rec.merge(r['motion_only_guard'],r[n])
    table=gate.u.rec.evaluate(rows,[*names,*[n+'_union' for n in names]])
    write_json(OUT/'report.json',dict(results=table,median_pair_s=float(np.median([r['seconds'] for r in found.values()]))))
    write_json(OUT/'events.json',rows)
    print(table)


if __name__=='__main__':
    run()
