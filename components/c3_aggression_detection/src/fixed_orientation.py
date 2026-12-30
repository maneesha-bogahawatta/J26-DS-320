"""Matched raw detector comparison on the CAVIAR pilot, no target-conditioned box selection."""
import os
import cv2
import torch
from src import fixed_pair_memory as m
from src.caviar_tile_detection_screen import detect
from src.foundation_io import write_json,sha256

OUT=m.Path('outputs/fixed_orientation_v1')
WEIGHTS=m.Path('weights/pose_candidates/yolo11s-pose.pt')


def clockwise(box,height):
    x,y,u,v=box
    return [height-v,x,height-y,u]


def run():
    os.environ['YOLO_CONFIG_DIR']=str(OUT.resolve()/'config')
    os.environ['YOLO_AUTOINSTALL']='false'
    torch.set_num_threads(4)
    from ultralytics import YOLO
    write_json(OUT/'plan.json',dict(script=sha256(__file__),reference=sha256(m.__file__),
              pilot=sha256(m.BASE/'audit.json'),weights=sha256(WEIGHTS),size=960,conf=.1,angles=[0,90]))
    detector=YOLO(str(WEIGHTS.resolve()))
    model=m.Memory(m.sup.prepare())
    report={}
    for scene in m.json.loads((m.BASE/'audit.json').read_text())['scenes']:
        name=scene['scenario']
        path=m.BASE/'raw'/(name+'.mpg')
        xml=m.BASE/'raw'/m.XML[name]
        if sha256(path)!=scene['video_sha256'] or sha256(xml)!=scene['xml_sha256']:
            raise ValueError('Pilot drift')
        start,stop=scene['scored_range_s']
        end=scene.get('fight_state_onset_s')
        fps=scene['fps']
        banks={'native':[],'clockwise':[]}
        cap=cv2.VideoCapture(str(path))
        try:
            for n in range(round(min(end or stop,stop)*fps)):
                ok,frame=cap.read()
                if not ok:
                    raise ValueError('Short video')
                if n<start*fps or (n-round(start*fps))%round(.4*fps):
                    continue
                for mode in banks:
                    img=frame if mode=='native' else cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
                    boxes,_=detect(detector,img,960,.1)
                    banks[mode].append((n/fps,0,boxes))
        finally:
            cap.release()
        write_json(OUT/(name+'.json'),banks)
        traces={k:m.forecast(m.tracked(v),model) for k,v in banks.items()}
        gt={int(f.get('number')):m.published(f) for f in m.ET.parse(xml).getroot().findall('frame')}
        rotated={n:{i:clockwise(b,frame.shape[0]) for i,b in boxes.items()} for n,boxes in gt.items()}
        ids=m.audit.published_fighters(xml)[1] if end is not None else []
        report[name]={}
        for mode,truth in [('native',gt),('clockwise',rotated)]:
            row=m.assess(traces[mode],end,truth,ids,fps)
            if ids:
                hits=[len(m.audit.best_unique_matches([truth[round(t*fps)][i] for i in ids],boxes))
                      for t,_,boxes in banks[mode] if 1<=round(end-t,6)<=3]
                row.update(both=hits.count(2),individual=sum(hits),ticks=len(hits))
            report[name][mode]=row
            print(name,mode,row,flush=True)
        write_json(OUT/(name+'_trace.json'),traces)
    write_json(OUT/'report.json',report)


if __name__=='__main__':
    run()
