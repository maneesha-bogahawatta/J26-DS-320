"""UT-Interaction transfer pilot. Activity starts only, never contact ground truth."""
from pathlib import Path
import sys, zipfile, os, json, re
import cv2
import numpy as np
import torch
from src import crossfit_cpu as study
from src.bus_prefix import prefix
from src.contact_gpu_inputs import archive_context
from src.foundation_io import sha256, write_json

D=Path('data/ut_interaction_20261218')
ROOT=Path('outputs/ut_transfer_20261218')
BUS=Path('outputs/bus_20261218/prefix.pt')


def boundaries(book):
    result={}
    for j,s in enumerate(book.sheets()):
        for i in range(2,s.nrows):
            key,kind,start,end=s.row_values(i)[1-j:5-j]
            if re.fullmatch(r'seq[0-9]+',str(key)) and kind in (2,4,5):
                if start<0 or end<=start:
                    raise ValueError(key)
                result[key]=min(result.get(key,int(start)),int(start))
    if set(result)!={f'seq{i}' for i in range(1,21)}:
        raise ValueError('Incomplete workbook')
    return result


def prepare(part):
    sys.path.insert(0,str(D/'xlrd-2.0.2-py2.py3-none-any.whl'))
    import xlrd
    frames=boundaries(xlrd.open_workbook(str(D/'labels.xls')))
    out=ROOT/str(part)
    rgb=out/'inputs/rgb'
    rgb.mkdir(parents=True,exist_ok=True)
    contexts=[]
    with zipfile.ZipFile(D/f'set{part}.zip') as z:
        for i in range((part-1)*10+1,part*10+1):
            key=f'seq{i}'
            video=D/(key+'.avi')
            data=z.read(video.name)
            if not video.exists():
                video.write_bytes(data)
            elif video.read_bytes()!=data:
                raise ValueError('File changed')
            cap=cv2.VideoCapture(str(video))
            fps=cap.get(cv2.CAP_PROP_FPS)
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            stop=frames[key]
            if not (fps>0 and 3*fps<stop<n):
                raise ValueError((key,fps,stop,n))
            digest=sha256(video)
            indices=list(range(0,stop,round(.4*fps)))
            records=[dict(t_s=f/fps,segment_id=0,source_frame_number=f,ids=[],score=None,train_target=None) for f in indices]
            if not (rgb/(key+'.npz')).exists():
                archive_context(rgb,{key:'external_evaluation'},dict(video_id=key,content_sha256=digest,video=str(video)),
                                {},dict(frame_index=np.asarray(indices),segment_id=np.zeros(len(indices),np.int32)),
                                dict(source_fps=fps,source_frames=n),records)
            contexts.append(dict(video_id=key,group=key,role='external_evaluation',start=0.,end=stop/fps,
                duration=n/fps,onset=None,records=records,fps=fps,rgb_sha256=sha256(rgb/(key+'.npz')),source_sha256=digest))
            print(key,fps,stop,n,flush=True)
    path=out/'inputs/benchmark.json'
    if not path.exists():
        write_json(path,dict(schema='c3_vjepa_contact_input_v1',contexts=contexts))
    elif json.loads(path.read_text())['contexts']!=contexts:
        raise ValueError('Changed inputs')
    if not (out/'features/encoding.json').exists():
        study.previous.encode(out)


def bus_scores(c,model,state):
    cap=cv2.VideoCapture(str(D/(c['video_id']+'.avi')))
    frames=[]
    idx=0
    for r in c['records']:
        frame=round(r['t_s']*cap.get(cv2.CAP_PROP_FPS))
        if frame!=r.get('source_frame_number',frame) or frame<idx:
            raise ValueError('Frame alignment mismatch')
        while idx<frame:
            if not cap.grab():
                raise ValueError('Frame missing')
            idx+=1
        ok,img=cap.read()
        if not ok:
            raise ValueError('Read failed')
        frames.append(img)
        idx+=1
    cap.release()
    features=[]
    for i in range(0,len(frames),12):
        for result in model.predict(frames[i:i+12],device='cpu',imgsz=320,verbose=False,conf=.2,max_det=12):
            features.append(prefix([result.keypoints.data.cpu().numpy()]))
    x=torch.tensor(np.stack(features))
    return (((x-state['mean'])/state['std'])@state['w']+state['b']).sigmoid().tolist()


def controls():
    import xml.etree.ElementTree as et
    from src.redid_dancing_screen import prepare as export
    out=ROOT/'controls'
    names=[]
    for i in range(1,4):
        xml=D/f'wk{i}gt.xml'
        name=f'Walk{i}'
        frames=et.parse(xml).getroot()
        assert frames.get('name')==name and 'fight' not in xml.read_text().lower()
        assert [int(r.get('number')) for r in frames]==list(range(len(frames)))
        dest=D/(name+'.avi')
        if not dest.exists():
            cap=cv2.VideoCapture(str(D/(name+'.mpg')))
            assert cap.get(5)==25
            size=(int(cap.get(3)),int(cap.get(4)))
            writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'FFV1'),25,size)
            assert writer.isOpened()
            for _ in frames:
                ok,im=cap.read()
                assert ok
                writer.write(im)
            writer.release()
            cap.release()
        count=cv2.VideoCapture(str(dest)).get(7)
        assert count==len(frames)
        names.append(name)
    if not (out/'inputs/benchmark.json').exists():
        export(out,names=names,videos=D,label_status='CAVIAR_Walk')
    if not (out/'features/encoding.json').exists():
        study.previous.encode(out)


def evaluate():
    torch.set_num_threads(4)
    os.environ['YOLO_CONFIG_DIR']=str(ROOT.resolve())
    from ultralytics import YOLO
    model=YOLO('yolo11n-pose.pt')
    state=torch.load(BUS,map_location='cpu',weights_only=True)['state']
    v1,v=study.previous.load_model(study.data.V1)
    p=study.p
    rows=[]
    controls_bundle=study.bundle(ROOT/'controls')
    for part in [1,2]:
        cs,folder,receipt=study.bundle(ROOT/str(part))
        refs=p.forecasts(cs,v1,folder,receipt,feature_loader=lambda c,d,r:p.features_for(c,d,r,pose=False))
        scores=[bus_scores(c,model,state) for c in cs]
        for name,values,threshold,config in [('V1',refs,v['threshold'],v.get('trial_config')),('Bus',scores,.5,None)]:
            labels={c['video_id']:dict(contact_s=c['end'],kind='activity_proxy',frame_interval_s=1/c['fps']) for c in cs}
            result,_=p.replay(cs,values,labels,threshold,scene_identity=True,policy_config=config)
            for r in result['sources']:
                lead=r['contact_s']-r['warnings'][0] if r['warnings'] else None
                rows.append(dict(model=name,part=part,source=r['source'],action_s=r['contact_s'],lead=lead,
                     early=sum(t<r['contact_s']-3 for t in r['warnings']),warnings=r['warnings'],
                     outcome='silent' if lead is None else 'premature' if lead>3 else 'late' if lead<1 else 'timely'))
    from collections import Counter
    summary={}
    for name in ('V1','Bus'):
        rr=[r for r in rows if r['model']==name]
        if len(rr)!=20 or len({r['source'] for r in rr})!=20:
            raise ValueError('Incomplete replay')
        seconds=sum(r['action_s']-3 for r in rr)
        early=sum(r['early'] for r in rr)
        summary[name]=dict(first=dict(Counter(r['outcome'] for r in rr)),premature_count=early,
            seconds=seconds,premature_per_hour=3600*early/seconds,verified_recall=None,control_fah=None)
    cs,folder,receipt=controls_bundle
    labels={c['video_id']:dict(contact_s=None,kind='walk',frame_interval_s=.04) for c in cs}
    refs=p.forecasts(cs,v1,folder,receipt,feature_loader=lambda c,d,r:p.features_for(c,d,r,pose=False))
    scores=[bus_scores(c,model,state) for c in cs]
    for name,values,threshold,config in [('V1',refs,v['threshold'],v.get('trial_config')),('Bus',scores,.5,None)]:
        result,_=p.replay(cs,values,labels,threshold,scene_identity=True,policy_config=config)
        summary[name].update(walk_seconds=result['negative_hours']*3600,
            walk_alarms=result['negative_false_alarms'],control_fah=result['false_alarms_per_control_hour'],
            walk_times={r['source']:r['warnings'] for r in result['sources']})
    print(summary)
    write_json(ROOT/'comparison.json',dict(summary=summary,rows=rows,bus=sha256(BUS),
        v1=sha256(study.data.V1/'experimental_head.pt'),labels=sha256(D/'labels.xls')))


if __name__=='__main__':
    if sys.argv[1]=='compare':
        evaluate()
    elif sys.argv[1]=='controls':
        controls()
    else:
        prepare(int(sys.argv[1]))
