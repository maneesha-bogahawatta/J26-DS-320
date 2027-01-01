"""Independent XD evaluation cohort. No model selection or training."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import cv2
from src import raw_trial_inputs as inputs
from src.foundation_io import sha256, write_json
from src.xd_audio_readiness import annotation_frames, class_codes
import json

OUT = Path('outputs/xd_external_20261217')
DATA = Path('data/dataset/XD-Violence')
AUDIT = Path('outputs/fight_system_v1/xd_audio_audit')


def roster(rows):
    selected = {}
    for r in sorted(rows, key=lambda a: a['clip']):
        if r['status']=='candidate' and r['domain']=='online_source':
            selected.setdefault(r['source'], r)
    return list(selected.values())


def prepare():
    base = inputs.ROOT
    known = {r['digest'] for r in json.loads((base/'plan.json').read_text())['rows']}
    ann = DATA/'annotation/annotations.txt'
    if sha256(ann)!=json.loads((AUDIT/'summary.json').read_text())['annotation_sha256']:
        raise ValueError('Changed annotations')
    annotations = annotation_frames(ann)
    with (AUDIT/'inventory.csv').open(encoding='utf-8-sig') as f:
        cohort = roster(csv.DictReader(f))
    rows = []
    for r in cohort:
        clip = r['clip']
        path = DATA/'Videos'/(clip+'.mp4')
        key = 'xd_'+hashlib.sha256(clip.encode()).hexdigest()[:16]
        cap = cv2.VideoCapture(str(path))
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if abs(fps-24)>.01 or n<190 or abs(n/fps-float(r['video_seconds']))>.15:
            raise ValueError(key)
        onset = None
        if r['scope']=='fight' and class_codes(clip)=={'B1'}:
            onset = annotations[clip][0][0]/24
            if abs(onset-float(r['publisher_onset_s']))>.001:
                raise ValueError(key)
        elif class_codes(clip)!={'A'} or clip in annotations:
            raise ValueError(key)
        digest = sha256(path)
        if digest in known:
            raise ValueError('Existing source '+key)
        known.add(digest)
        rows.append(dict(role='eval',key=key,group=r['source'],video=str(path),digest=digest,
                         onset=onset,start=0.,end=n/fps if onset is None else onset))
    (OUT/'samples').mkdir(parents=True,exist_ok=True)
    manifest = OUT/'external.json'
    if manifest.exists() and json.loads(manifest.read_text()) != rows:
        raise ValueError('Roster changed')
    if not manifest.exists():
        write_json(manifest,rows)
    print(len(rows),sum(r['onset'] is not None for r in rows),sum(r['end'] for r in rows),flush=True)
    inputs.ROOT = OUT
    with ThreadPoolExecutor(3) as pool:
        hashes = {}
        for i,(r,h) in enumerate(zip(rows,pool.map(inputs.extract,rows),strict=True)):
            hashes[r['key']] = h
            if i%20==0:
                print('Complete', i+1,flush=True)
    write_json(OUT/'eval.json',hashes)


if __name__=='__main__':
    prepare()
