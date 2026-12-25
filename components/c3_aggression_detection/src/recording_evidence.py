"""Read-only, offline recording provenance and timing audit."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from src.redid_timebases import avi_timebase


def fingerprint(path):
    with path.open('rb') as f:
        clock = avi_timebase(f.read(131072))
        f.seek(0)
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    rate = clock['fps_numerator']/clock['fps_denominator']
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(path)
    i, sampled = 0, []
    try:
        while video.grab():
            if i == round(len(sampled)*rate):
                ok, frame = video.retrieve()
                if not ok:
                    raise ValueError(path)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray,(32,18),interpolation=cv2.INTER_AREA)
                sampled.append(small.astype(np.float32).flatten())
            i += 1
    finally:
        video.release()
    return dict(sha256=digest, fps=rate, header_frames=clock['frame_count'],
                read_frames=i), np.stack(sampled)


def overlap(x,y):
    # Require an uninterrupted series of visually close thumbnail pairs.
    def unit(a):
        c = a-a.mean(axis=1,keepdims=True)
        n = np.linalg.norm(c,axis=1,keepdims=True)
        return np.where(n>5*np.sqrt(a.shape[1]), c/np.maximum(n,1), 0)
    mask = unit(x) @ unit(y).T >= .97
    for _ in range(4):
        mask = mask[:-1,:-1] & mask[1:,1:]
    return bool(mask.any())


def timeline(times, seconds):
    if not times or min(times)<0 or max(times)>=seconds or not np.isfinite(times).all():
        raise ValueError('Invalid timeline')
    return dict(first_s=min(times), intervals=len(times),
                full_history=min(times)>=3, at_least_one_second=min(times)>=1)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    base = Path('outputs')
    old = json.loads((base/'redid_split_first_v1/results.json').read_text())
    roles = {'fit':set(old['fit_ids']), 'development':set(old['dev_ids']),
             'replay':{r['source'] for v in old['full_replays'].values()
                       for r in v['candidate']['sources'] if r['contact_s'] is not None}}
    with (base/'first_contact_annotations_v2/redid_publisher_intervals.csv').open() as f:
        records = [r for r in csv.DictReader(f) if r['label']=='fight']
    audit, samples = {}, {}
    for name in sorted({r['source'] for r in records}):
        file = base/'first_contact_full_v1/redid'/(name+'.avi')
        facts, samples[name] = fingerprint(file)
        group = [k for k,v in roles.items() if name in v]
        if len(group)>1:
            raise ValueError('Overlapping groups')
        subset = [r for r in records if r['source']==name]
        error = max(abs(float(r['start_s'])-int(r['start_frame'])/facts['fps']) for r in subset)
        facts.update(timeline([float(r['start_s']) for r in subset],facts['read_frames']/facts['fps']))
        facts.update(role=group[0] if group else 'unassigned',clock_error_s=error,
                     ends_past_length=sum(int(r['end_frame'])>facts['read_frames'] for r in subset))
        audit[name] = facts
    flags = [(a,b) for a,b in itertools.combinations(samples,2) if overlap(samples[a],samples[b])]
    summary = dict(sources=len(audit),intervals=len(records),unique_files=len({r['sha256'] for r in audit.values()}),
                roles=dict(Counter(r['role'] for r in audit.values())),
                frame_mismatches=sum(r['header_frames']!=r['read_frames'] for r in audit.values()),
                short_1s=sum(not r['at_least_one_second'] for r in audit.values()),
                full_3s=sum(r['full_history'] for r in audit.values()),
                unassigned_full=[k for k,r in audit.items() if r['role']=='unassigned' and r['full_history']],
                max_clock_error_s=max(r['clock_error_s'] for r in audit.values()),
                ends_past_length=sum(r['ends_past_length'] for r in audit.values()),similarity_flags=flags)
    out.mkdir(parents=True,exist_ok=False)
    (out/'audit.json').write_text(json.dumps(dict(summary=summary,records=audit),indent=2))
    print(summary)


if __name__=='__main__':
    run(Path('outputs/recording_evidence_20261216'))
