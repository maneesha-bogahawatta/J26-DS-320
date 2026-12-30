"""Verify the winning motion region using past and current images, without participant labels."""
import os
import time
from collections import defaultdict
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from src import backward_guard as g,proposal_tiles as tiles,phase_controls as pc
from src.foundation_io import write_json,sha256

OUT=g.OUT/'witness'
BASE=g.OUT/'results.json'
read=g.run.read
POLICIES=('language','near','linked','joint')


def focus(frame,xy,pad):
    x,y=xy
    if not 0<=x<=20 or not 0<=y<=6 or pad not in (0,40):
        raise ValueError('Bad location')
    full=cv2.resize(frame,(640,360),interpolation=cv2.INTER_LINEAR)
    left=max(0,min(400-2*pad,20*x-pad))
    top=max(0,min(120-2*pad,20*y-pad))
    side=240+2*pad
    return full[top:top+side,left:left+side]


def detect(model,images):
    out=[]
    for result in model.predict(images,classes=[0],conf=.16,iou=.65,imgsz=640,device='cpu',verbose=False):
        b=result.boxes.data.cpu().numpy()[:,:5]
        if len(b):
            pts=result.keypoints.data.cpu().numpy().reshape(len(b),51)
            out.append(np.column_stack((b,pts)))
        else:
            out.append(np.empty((0,56)))
    return out


def witness(model,encoder,axis,images,xy,times,segments):
    start=time.perf_counter()
    pose=detect(model,[focus(frame,xy,40) for frame in images])
    info=tiles.evidence(pose,times,segments)
    pose_time=time.perf_counter()-start
    x=torch.from_numpy(pc.cp.vm.am.encode(focus(images[-1],xy,0),*encoder))
    margins=F.normalize(x.double(),dim=0)@axis.T
    votes=int((margins>0).sum())
    return dict(**info,votes=votes,language=votes>=3,joint=votes>=3 and info['linked'],
                pose_seconds=pose_time,seconds=time.perf_counter()-start,
                boxes=[p[:,:5].tolist() for p in pose],xy=xy)


def proposals(rows,data):
    bank=defaultdict(list)
    for i in range(5):
        path=g.run.OUT/f'fold{i}.pt'
        if sha256(path)!=read(g.run.OUT/'frozen.json')[path.name]:
            raise ValueError('Parent drift')
        state=torch.load(path,map_location='cpu',weights_only=True)
        nets=[]
        for weights in state['models']:
            net=g.pm.network()
            net.load_state_dict(weights)
            nets.append(net.eval())
        for row in rows:
            if row['fold']!=i or not row['both']:
                continue
            k=row['key']
            if k in state['train']+state['dev']:
                raise ValueError('Source overlap')
            x,t,_,_,idx=data[k]
            z,loc=g.pm.predict(nets,x)
            for stamp in row['both']:
                j=t.tolist().index(stamp)
                if float(z[j])<=state['level']:
                    raise ValueError('Proposal mismatch')
                bank[k].append((i,stamp,int(idx[j]),loc[j].tolist()))
    return bank


def run():
    os.environ['YOLO_CONFIG_DIR']=str(OUT.resolve()/'settings')
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_AUTOINSTALL']='false'
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    from ultralytics import YOLO
    write_json(OUT/'plan.json',dict(script=sha256(__file__),prior=sha256(BASE),weights=sha256(tiles.WEIGHT),
        primary='joint',policies=POLICIES,region='240px CLIP, 320px pose, same box at previous tick',
        prompt=sha256(tiles.gate.__file__),posthoc=True,contact_as_input=False))
    rows=read(BASE)['rows']
    sources=g.run.m.fc.sources()
    bank=proposals(rows,g.f.inputs())
    encoder=pc.vision()
    axis=torch.tensor(read(tiles.gate.OUT/'axes.json'),dtype=torch.double)
    detector=YOLO(str(tiles.WEIGHT))
    detector.fuse(verbose=False)
    results=[]
    for k,items in sorted(bank.items()):
        r=sources[k]
        if sha256(r['video'])!=r['digest']:
            raise ValueError('Video drift')
        with np.load(g.run.m.fc.ROOT/(k+'.npz')) as z:
            ids=z['idx'].tolist()
            scenes=z['segment'].tolist()
        required=set()
        for _,t,n,_ in items:
            j=ids.index(n)
            if j<1 or r['times'][j]!=t or scenes[j]!=scenes[j-1] or t-r['times'][j-1]>.6:
                raise ValueError('Unusable history')
            required.update(ids[j-1:j+1])
        frames=dict(g.run.m.fc.view.frames(r['video'],required))
        for i,t,n,xy in items:
            path=OUT/'cache'/f'{k}_{n}_{xy[0]}_{xy[1]}.json'
            j=ids.index(n)
            if not path.exists():
                result=witness(detector,encoder,axis,[frames[ids[j-1]],frames[n]],xy,
                               r['times'][j-1:j+1],scenes[j-1:j+1])
                write_json(path,dict(**result,digest=r['digest'],frame=n,t=t))
            item=read(path)
            if item['digest']!=r['digest'] or item['t']!=t or item['xy']!=xy:
                raise ValueError('Cache drift')
            results.append(dict(**item,key=k,fold=i))
        print(k,len(results),flush=True)
    write_json(OUT/'evidence.json',results)
    lookup={(r['key'],r['fold'],r['t']):r for r in results}
    for row in rows:
        for mode in POLICIES:
            keep=[t for t in row['both'] if lookup[row['key'],row['fold'],t][mode]]
            row['w_'+mode]=g.trial.rec.merge(row['motion_only_guard'],keep)
    table=g.trial.rec.evaluate(rows,['motion_only_guard','both_guard',*['w_'+mode for mode in POLICIES]])
    write_json(OUT/'results.json',dict(rows=rows,table=table))
    for r in table:
        print(r['model'],r['timely'],r['premature'],r['mean'])


if __name__=='__main__':
    run()
