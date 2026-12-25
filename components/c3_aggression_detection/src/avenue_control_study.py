"""Paired offline evaluation on the publisher's normal Avenue partition only."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import torch

from src import crossfit_cpu as study
from src.redid_dancing_screen import prepare
from src.foundation_io import sha256, write_json


DATA = Path('data/cuhk_avenue_20261216')
OUT = Path('outputs/avenue_controls_20261216')
IDS = tuple(f'avenue_train_{i:02d}' for i in range(1,17))
STATUS = 'publisher_normal_with_possible_outliers'


def extract(archive):
    folder = DATA/'normal'
    folder.mkdir(exist_ok=True)
    files = {}
    with ZipFile(archive) as z:
        for key in IDS:
            member = 'Avenue Dataset/training_videos/'+key[-2:]+'.avi'
            if z.namelist().count(member)!=1 or z.getinfo(member).file_size>150_000_000:
                raise ValueError(member)
            content = z.read(member)
            dest = folder/(key+'.avi')
            if dest.exists():
                if dest.read_bytes()!=content:
                    raise ValueError('Existing recording differs')
            else:
                with dest.open('xb') as f:
                    f.write(content)
            cap = cv2.VideoCapture(str(dest))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                count = 0
                while cap.grab():
                    count+=1
                if not 0<fps<200 or count!=cap.get(cv2.CAP_PROP_FRAME_COUNT) or count==0:
                    raise ValueError(member)
            finally:
                cap.release()
            files[key]=dict(member=member,frames=count,fps=fps,sha256=sha256(dest))
    if len({f['sha256'] for f in files.values()})!=16:
        raise ValueError('Duplicate content')
    print('Frames',sum(f['frames'] for f in files.values()),flush=True)
    return files


def aggregate(rows, files):
    if len(rows)!=len(files) or {r['source'] for r in rows}!=set(files):
        raise ValueError('Unpaired files')
    seconds=0.
    alarms=0
    for r in rows:
        meta=files[r['source']]
        duration=meta['frames']/meta['fps']
        if (r['start_s']!=0 or abs(r['end_s']-duration)>1e-6 or
            not 0<r['covered']<=r['decisions'] or r['contact_s'] is not None or
            any(not 0<=t<duration for t in r['warnings']) or
            r['warnings']!=sorted(set(r['warnings']))):
            raise ValueError('Incomplete control record')
        seconds+=duration
        alarms+=len(r['warnings'])
    return dict(clips=len(files),seconds=seconds,alarms=alarms,
                clips_with_alarms=sum(bool(r['warnings']) for r in rows),
                per_hour=3600*alarms/seconds,recall=None,
                covered=sum(r['covered'] for r in rows),decisions=sum(r['decisions'] for r in rows))


def run(out,archive):
    torch.set_num_threads(2)
    files=extract(archive)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'comparison.json').exists():
        raise FileExistsError('Use a new output folder')
    if not (out/'inputs/benchmark.json').exists():
        prepare(out,names=IDS,videos=DATA/'normal',label_status=STATUS)
    if not (out/'features/encoding.json').exists():
        study.previous.encode(out)
    contexts,folder,receipt=study.bundle(out)
    if len(contexts)!=len(files) or any(
            c['source_sha256']!=files[c['video_id']]['sha256'] or c['label_status']!=STATUS
            for c in contexts):
        raise ValueError('Stale inputs')
    labels={k:dict(contact_s=None,kind=STATUS,frame_interval_s=0.) for k in files}
    result=dict(files=files,source='CUHK Avenue training partition',models={})
    p=study.p
    for name,root in [('V1',study.data.V1),('Crossfit',study.ROOT)]:
        model,state=study.previous.load_model(root)
        if set(files).intersection(state['fit_ids']+state['dev_ids']):
            raise ValueError('Overlapping source ID')
        scores=p.forecasts(contexts,model,folder,receipt,
                           feature_loader=lambda c,d,r:p.features_for(c,d,r,pose=False))
        report,_=p.replay(contexts,scores,labels,state['threshold'],scene_identity=True,
                          policy_config=state.get('trial_config'))
        rows=report['sources']
        stats=aggregate(rows, files)
        if abs(stats['per_hour']-report['false_alarms_per_control_hour'])>1e-8:
            raise ValueError('Rate mismatch')
        print(name,stats,flush=True)
        result['models'][name]=dict(summary=stats,checkpoint_sha256=sha256(root/'experimental_head.pt'),
            counts={r['source']:len(r['warnings']) for r in rows})
    write_json(out/'comparison.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,default=DATA/'Avenue_Dataset.zip')
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    run(args.out,args.archive)
