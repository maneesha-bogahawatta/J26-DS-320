"""Fetch Edinburgh BEHAVE and prepare causal, explicitly weak activity-onset proxies.

All subclips belong to one recording-session group and are fitting-only.
Fight activity boundaries are never promoted to verified physical contact.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen

import cv2
import numpy as np

from src.contact_gpu_inputs import archive_context
from src.foundation_io import sha256, write_json


BASE = 'https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/'
FILES = ('1-11200.avi', '35450-47160.avi', '47300-58400.avi', '59800-66750.avi')
GROUP = 'edinburgh_behave_clip1_session'
CALM = {'InGroup', 'Approach', 'WalkTogether', 'Meet', 'Split', 'Ignore', 'Following', 'RunTogether'}


def parse_markup(text):
    rows, rejected = [], []
    for number, line in enumerate(text.splitlines()[1:], 2):
        match = re.search(r';\s*(\d+)\s*;\s*(\d+)\s*;[;\s]*([A-Za-z]+)', line)
        if not match:
            if line.strip():
                rejected.append(dict(line=number, reason='unrecognized_format'))
            continue
        start, end, label = match.groups()
        if int(end) <= int(start) or label not in CALM | {'Fight', 'Chase'}:
            rejected.append(dict(line=number, reason='invalid_interval_or_label'))
            continue
        rows.append(dict(start=int(start), end=int(end), label=label, line=number))
    if not any(row['label'] == 'Fight' for row in rows):
        raise ValueError('Publisher markup contains no usable Fight intervals')
    return rows, rejected


def fight_episodes(rows):
    merged = []
    for start, end in sorted((r['start'], r['end']) for r in rows if r['label'] == 'Fight'):
        if merged and start <= merged[-1][1]+1:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def negative_eligible(start, end, episodes):
    # Reject overlap and a six-second margin around every annotated fight.
    return all(end < fight_start-150 or start > fight_end+150 for fight_start, fight_end in episodes)


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out/'raw'
    raw.mkdir(exist_ok=True)
    for name in ('index.html', 'markup.txt', *FILES):
        destination = raw/name
        if destination.exists():
            continue
        partial = destination.with_suffix(destination.suffix+'.partial')
        with urlopen(BASE+name, timeout=45) as response, partial.open('wb') as target:
            shutil.copyfileobj(response, target, length=1024*1024)
        partial.rename(destination)
        print('Downloaded', name, destination.stat().st_size, flush=True)
    receipt = dict(schema='c3_behave_release_v1', publisher_url=BASE,
        interpretation='Acted activity intervals; first physical contact unverified; all labels weak',
        group=GROUP, files={name: sha256(raw/name) for name in ('index.html', 'markup.txt', *FILES)})
    write_json(args.out/'release.json', receipt)
    rows, rejected = parse_markup((raw/'markup.txt').read_text())
    episodes = fight_episodes(rows)
    jobs, videos, rejected_media = [], {}, []
    for name in FILES:
        first, last = map(int, Path(name).stem.split('-'))
        path = raw/name
        capture = cv2.VideoCapture(str(path))
        fps, count = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if abs(fps-25.) > 1.e-3 or abs(count-(last-first+1)) > 2:
            rejected_media.append(dict(file=name, fps=fps, decoded_frames=count,
                advertised_frames=last-first+1, reason='frame_range_mismatch; no inferred timestamp correction'))
            continue
        videos[name] = dict(path=path, first=first, last=last, fps=fps, count=count)
        for onset, end in episodes:
            if first+175 <= onset < last:
                jobs.append(dict(file=name, start=onset-150, end=onset-25,
                    onset=onset, label='Fight_activity_onset_proxy'))
    # Freeze one eight-second center context for each of eight longest safe
    # labeled benign intervals; never treat unlabeled footage as a negative.
    for row in sorted(rows, key=lambda r: (-(r['end']-r['start']), r['start'])):
        if row['label'] not in CALM or row['end']-row['start'] < 250:
            continue
        middle = (row['start']+row['end'])//2
        start, end = middle-100, middle+100
        containing = [name for name, v in videos.items() if v['first'] <= start and end <= v['last']]
        if (not containing or not negative_eligible(start, end, episodes)
                or any(start <= job['end'] and end >= job['start'] for job in jobs)):
            continue
        jobs.append(dict(file=containing[0], start=start, end=end, onset=None, label=row['label']))
        if sum(job['onset'] is None for job in jobs) == 8:
            break
    if not any(job['onset'] is not None for job in jobs) or not any(job['onset'] is None for job in jobs):
        raise ValueError('Transfer requires eligible weak positive and negative contexts')
    write_json(args.out/'sampling_plan.json', dict(jobs=jobs, episodes=episodes, rejected_markup=rejected,
        rejected_media=rejected_media,
        release_sha256=sha256(args.out/'release.json'), test_sources=0,
        use='fitting_only; group-level benign activity labels remain weak scene-negative proxies'))
    inputs = args.out/'inputs'
    rgb = inputs/'rgb'
    rgb.mkdir(parents=True, exist_ok=False)
    contexts = []
    for number, job in enumerate(jobs):
        video = videos[job['file']]
        first, fps = video['first'], video['fps']
        start, end = (job['start']-first)/fps, (job['end']-first)/fps
        onset = (job['onset']-first)/fps if job['onset'] is not None else None
        indices = np.arange(job['start']-first, job['end']-first, 10, dtype=np.int64)
        records = []
        for frame in indices:
            t = float(frame/fps)
            lead = onset-t if onset is not None else None
            target = int(1.1 <= lead <= 2.9) if lead is not None else 0
            if lead is not None and (lead < 1.1 or abs(lead-3.) < .1):
                target = None
            records.append(dict(t_s=t, segment_id=0, ids=[], score=None,
                source_frame_number=int(frame), train_target=target))
        key = f'behave_clip1_{number:03d}'
        source = dict(video_id=key, video=str(video['path']), content_sha256=sha256(video['path']))
        arrays = dict(segment_id=np.zeros(len(indices), np.int32), frame_index=indices)
        metadata = dict(source_fps=fps, source_frames=video['count'])
        archive_context(rgb, {key: 'auxiliary_fit'}, source, {}, arrays, metadata, records)
        contexts.append(dict(video_id=key, group=GROUP, role='fit', start=start, end=end,
            duration=video['count']/fps, onset=onset, records=records,
            rgb_sha256=sha256(rgb/f'{key}.npz'), label_status='weak_activity_proxy',
            source_file=job['file'], source_sha256=source['content_sha256']))
        print(key, job['label'], len(records), flush=True)
    write_json(inputs/'benchmark.json', dict(schema='c3_vjepa_contact_input_v1',
        dataset='Edinburgh_BEHAVE', release_sha256=sha256(args.out/'release.json'),
        sampling_plan_sha256=sha256(args.out/'sampling_plan.json'), contexts=contexts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    prepare(parser.parse_args())
