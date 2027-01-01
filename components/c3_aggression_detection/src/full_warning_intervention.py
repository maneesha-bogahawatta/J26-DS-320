"""Retrospective full-pipeline sensitivity study. Never use to produce training labels."""
from hashlib import sha256 as digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2
import numpy as np
import torch
from src import single_pass_player as sp, warning_attribution as wa
from src.foundation_io import sha256,write_json,write_csv

OUT=Path('outputs/full_intervention_20261226')
read=sp.rec.read


def masks(rectangles):
    m,_=wa.teacher.masks((360,640),rectangles)
    # Preserve the count inside the encoder's centre crop AND the full image.
    alt=np.empty_like(m)
    alt[:,:140]=m[:,500:]
    alt[:,500:]=m[:,:140]
    alt[:,140:500]=np.roll(m[:,140:500],180,axis=1)
    return m,alt


def build(path,cutoff,regions,folder):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    fps=cap.get(5)
    count=round(cutoff*fps)+1
    if abs((count-1)/fps-cutoff)>1e-7 or (cap.get(3),cap.get(4))!=(640,360):
        raise ValueError('Source time base')
    modes=['participant','shift']
    outputs={k:folder/(k+'.avi') for k in modes}
    writers={k:cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'FFV1'),fps,(640,360)) for k,p in outputs.items()}
    hashes={k:digest() for k in modes}
    logs=[]
    try:
        for i in range(count):
            ok,image=cap.read()
            if not ok or not all(w.isOpened() for w in writers.values()):
                raise ValueError('Decode or encode failed')
            m,q=masks(regions.get(i,[]))
            logs.append(dict(frame=i,pixels=int(np.count_nonzero(m)),centre=int(np.count_nonzero(m[:,140:500])),
                             overlap=int(np.count_nonzero(m&q))))
            for k,mask in zip(modes,(m,q)):
                # Local inpainting on this frame alone, before all model inputs.
                view=cv2.inpaint(image,mask,5,cv2.INPAINT_TELEA) if mask.any() else image
                hashes[k].update(view)
                writers[k].write(view)
    finally:
        cap.release()
        for w in writers.values():
            w.release()
    for k,p in outputs.items():
        check=cv2.VideoCapture(str(p))
        h=digest()
        try:
            if check.get(5)!=fps or check.get(7)!=count:
                raise ValueError('Lost timing')
            for i in range(count):
                ok,frame=check.read()
                if not ok:
                    raise ValueError('Missing intervention frame')
                h.update(frame)
            if h.digest()!=hashes[k].digest():
                raise ValueError('Lossless validation failed')
        finally:
            check.release()
    return outputs,logs


def classify(original,participant,shift,area):
    if area==0:
        return 'no_published_region'
    if participant is None and shift==original:
        return 'specific_loss'
    if participant==shift==original:
        return 'unchanged'
    return 'ambiguous'


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    archive=wa.teacher.boxes.ROOT/'person_bboxes.zip'
    audit=read(Path('outputs/redid_pair_annotation_audit_v1/results.json'))
    if sha256(archive)!=audit['archives_sha256'][archive.name]:
        raise ValueError('Annotation drift')
    ids={r['source']:r['participant_ids'] for r in audit['sources']}
    sources=sp.rec.m.fc.sources()
    events=read(sp.rec.OUT/'events.json')
    hits=[r for r in events if r['contact'] is not None and r['motion_only_guard']
          and 1<=r['contact']-r['motion_only_guard'][0]<=3]
    if len(hits)!=5:
        raise ValueError('Incomplete cohort')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),player=sha256(sp.__file__),
        roster=sha256(sp.rec.OUT/'events.json'),archive=sha256(archive),retrospective=True,
        keys=[r['key'] for r in hits],endpoint='loss by original first warning with shifted time unchanged'))
    player=None
    results=[]
    with ZipFile(archive) as people:
        for r in hits:
            k,fold,cut=r['key'],r['fold'],r['motion_only_guard'][0]
            if player is None or player.fold!=fold:
                player=sp.Player(fold)
                torch.set_num_threads(1)
            src=sources[k]
            video=Path(src['video'])
            if sha256(video)!=src['digest'] or src['digest'] in player.primary.excluded:
                raise ValueError('Source excluded')
            def replay(mode,path):
                dest=OUT/k/mode
                receipt=dest/'receipt.json'
                if not receipt.exists():
                    player.play(path,dest,stop=lambda t:t>=cut)
                rec=read(receipt)
                if (rec['hashes']!=player.hashes or rec['video']!=sha256(path)
                    or rec['trace']!=sha256(dest/'trace.csv') or rec['fold']!=fold):
                    raise ValueError('Receipt drift')
                last=rec['last']
                if last['t']>cut or (not last['branch'] and last['t']!=cut):
                    raise ValueError('Incomplete replay')
                return (last['t'] if last['branch'] else None),last['branch']
            print(k,cut,flush=True)
            original,branch=replay('original',video)
            if original!=cut:
                raise ValueError('Original first warning changed')
            with TemporaryDirectory(dir=OUT) as folder:
                paths,logs=build(video,cut,wa.regions(people,k,ids[k]),Path(folder))
                write_csv(OUT/k/'areas.csv',logs)
                area=sum(x['pixels'] for x in logs)
                a,ab=replay('participant',paths['participant'])
                b,bb=replay('shift',paths['shift'])
                result=dict(key=k,original=original,branch=branch,participant=a,participant_branch=ab,
                    shift=b,shift_branch=bb,frames=len(logs),masked=sum(x['pixels']>0 for x in logs),
                    at_warning=logs[-1]['pixels'],overlap=sum(x['overlap'] for x in logs)/area if area else None,
                    status=classify(original,a,b,area))
                results.append(result)
                write_json(OUT/k/'result.json',result)
                print(result,flush=True)
    write_csv(OUT/'results.csv',results)


if __name__=='__main__':
    run()
