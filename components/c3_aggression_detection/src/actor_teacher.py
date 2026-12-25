"""Privileged training views. Annotation access is isolated from student inference."""
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image, ImageOps

from src import audit_redid_pair_annotations as boxes, semantic_frames as sf
from src.interval_transfer import raw

OUT = sf.ROOT/'teacher'


def masks(shape, rectangles):
    """Actor region and same area translated by half an image width."""
    h,w = shape
    mask = np.zeros((h,w),np.uint8)
    for x,y,bw,bh in rectangles:
        mask[max(0,y):min(h,y+bh),max(0,x):min(w,x+bw)] = 255
    return mask, np.roll(mask,w//2,axis=1)


def encode(frame, model, mean, std):
    im = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    x = np.asarray(ImageOps.fit(im,(224,224),method=Image.Resampling.BICUBIC),dtype=np.float32)
    x = (x/255-mean)/std
    return model.run(None,{'pixel_values':x.transpose(2,0,1)[None].copy()})[0][0]


def build(row, actions, persons, model, mean, std):
    key = row['key']
    if sf.sha256(Path(row['video'])) != row['digest']:
        raise ValueError('Source hash drift')
    a = boxes.rows(actions,f'actions_annotations/{key}_act.txt',5)
    onset,_,left,_,right = min((p for p in a if p[3]=='fight'),key=lambda p:int(p[0]))
    cap = cv2.VideoCapture(row['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps = cap.get(5)
        if (cap.get(3),cap.get(4)) != (640.,360.) or abs(int(onset)/fps-row['end']) > 1e-6:
            raise ValueError('Timebase mismatch '+key)
        annotation = {}
        for frame,x,y,w,h,kind,who in boxes.rows(persons,f'annotation/{key}_ann.txt',7):
            lead = (int(onset)-int(frame))/fps
            if kind=='person' and who in {left,right} and 1.1 <= lead <= 2.9:
                annotation.setdefault(int(frame),[]).append(tuple(map(int,(x,y,w,h))))
        # Sample within the teacher's training interval, independent of model scores.
        ids = sorted(annotation)
        chosen = sorted(set(ids[int(q)] for q in np.linspace(0,len(ids)-1,3))) if ids else []
        records = []
        for index in chosen:
            if not cap.set(1,index) or abs(cap.get(1)-index)>.01:
                raise ValueError('Seek failure')
            ok,frame = cap.read()
            if not ok:
                raise ValueError('Bad frame')
            actor, placebo = masks((360,360), [(x-140,y,w,h) for x,y,w,h in annotation[index] if x+w>140 and x<500])
            # CLIP uses a centre crop. Keep affected area equal for both interventions.
            if not actor.any():
                continue
            frame = np.ascontiguousarray(frame[:,140:500])
            views = [frame] + [cv2.inpaint(frame,m,5,cv2.INPAINT_TELEA) for m in (actor,placebo)]
            codes = np.stack([encode(v,model,mean,std) for v in views])
            records.append((index, codes, int(np.count_nonzero(actor)),len(annotation[index])))
        return records
    finally:
        cap.release()


def run():
    cv2.setNumThreads(1)
    cfg = raw.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    model = sf.session('vision')
    audit = raw.read(Path('outputs/redid_pair_annotation_audit_v1/results.json'))
    for name,digest in audit['archives_sha256'].items():
        if sf.sha256(boxes.ROOT/name)!=digest:
            raise ValueError('Publisher archive changed')
    OUT.mkdir(exist_ok=True)
    receipts = {}
    with ZipFile(boxes.ROOT/'actions_bboxes.zip') as actions, ZipFile(boxes.ROOT/'person_bboxes.zip') as persons:
        for row in raw.read(sf.ROOT/'frames.json'):
            if row['label']['contact_s'] is None:
                continue
            key = row['key']
            path = OUT/(key+'.npz')
            if not path.exists():
                data = build(row,actions,persons,model,mean,std)
                with path.with_suffix('.tmp').open('wb') as f:
                    np.savez(f, ids=[r[0] for r in data], x=np.array([r[1] for r in data]),
                             area=[r[2] for r in data], count=[r[3] for r in data],
                             digest=row['digest'], model=sf.HASHES['vision'], code=sf.sha256(Path(__file__)))
                path.with_suffix('.tmp').replace(path)
            with np.load(path,allow_pickle=False) as d:
                if (str(d['digest'])!=row['digest'] or str(d['code'])!=sf.sha256(Path(__file__))
                        or str(d['model'])!=sf.HASHES['vision']):
                    raise ValueError('Teacher cache drift')
                receipts[key] = dict(n=len(d['ids']),sha=sf.sha256(path))
            print(key,receipts[key]['n'],flush=True)
    sf.write_json(OUT/'receipt.json',dict(train_only=True,sources=receipts,archives=audit['archives_sha256']))


if __name__=='__main__':
    run()
