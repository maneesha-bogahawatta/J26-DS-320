"""Reconcile full-history Re-DID contact clocks and separate controls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from src import raw_trial_cpu as raw, raw_trial_inputs as inputs

ROOT=Path('outputs/redid26_cpu_20261217')
SOURCE=Path('outputs/recording_evidence_20261216/audit.json')


def manifest():
    rows=[]
    for key,r in raw.read(SOURCE)['records'].items():
        if not r['full_history']:
            continue
        if r['clock_error_s']!=0 or r['first_s']<3 or r['header_frames']!=r['read_frames']:
            raise ValueError(key)
        rows.append(dict(key=key,video=str(Path('outputs/first_contact_full_v1/redid')/(key+'.avi')),
                         onset=r['first_s'],start=0.,end=r['first_s'],fps=r['fps'],digest=r['sha256'],
                         group=r['role'],role='fit'))
    for folder,group in [('data/redid_dancing_controls_v1','dance'),('data/cuhk_avenue_20261216/normal','avenue')]:
        for path in sorted(Path(folder).glob('*.avi')):
            cap=cv2.VideoCapture(str(path))
            fps=cap.get(cv2.CAP_PROP_FPS)
            end=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps
            cap.release()
            rows.append(dict(key=path.stem,video=str(path),onset=None,start=0.,end=end,fps=fps,
                             digest=raw.sha256(path),group=group,role='fit'))
    if [sum(r['group']==g for r in rows) for g in ('fit','development','replay','dance','avenue')]!=[16,4,6,4,16]:
        raise ValueError('Unmatched roster')
    if len({r['digest'] for r in rows})!=len(rows):
        raise ValueError('Repeated video')
    return rows


def checked(r):
    if raw.sha256(Path(r['video']))!=r['digest']:
        raise ValueError('Changed input')
    return inputs.extract(r)


def prepare():
    rows=manifest()
    (ROOT/'samples').mkdir(parents=True,exist_ok=False)
    inputs.ROOT=ROOT
    with ThreadPoolExecutor(3) as pool:
        hashes=dict(zip([r['key'] for r in rows],pool.map(checked,rows),strict=True))
    raw.write_json(ROOT/'fit.json',hashes)
    raw.write_json(ROOT/'roster.json',rows)
    print('Checked',len(rows),'files')


if __name__=='__main__':
    prepare()
