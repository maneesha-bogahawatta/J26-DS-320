"""Audit local XD-Violence test media for a future causal audio comparison."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess

from src.foundation_io import sha256, write_csv, write_json


def class_codes(stem):
    return set(stem.rsplit('_label_', 1)[-1].split('-'))-{'0'}


def annotation_frames(path):
    result = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        fields = line.split()
        if not fields:
            continue
        name, *frames = fields
        if name in result or len(frames) < 2 or len(frames) % 2:
            raise ValueError(f'Ambiguous annotation line for {name}')
        converted = [int(frame) for frame in frames]
        pairs = list(zip(converted[::2], converted[1::2], strict=True))
        if converted != sorted(converted) or converted[0] < 0 or any(a >= b for a, b in pairs):
            raise ValueError(f'Invalid interval annotation for {name}')
        result[name] = pairs
    return result


def media_properties(video):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
        'stream=codec_type,avg_frame_rate,duration:format=duration', '-of', 'json', str(video)],
        capture_output=True, check=True, text=True, timeout=30)
    info = json.loads(result.stdout)
    image = next(stream for stream in info['streams'] if stream['codec_type'] == 'video')
    audio = next((stream for stream in info['streams'] if stream['codec_type'] == 'audio'), None)
    duration = float(image.get('duration', info['format']['duration']))
    audio_duration = float(audio.get('duration', info['format']['duration'])) if audio else 0.
    return duration, float(Fraction(image['avg_frame_rate'])), audio_duration


def audit_one(video, annotations):
    name = video.stem
    group = name.split('__#', 1)[0]
    classes = class_codes(name)
    domain = 'online_source' if re.fullmatch(r'v=[\w-]{11}', group) else 'other_source'
    if classes not in ({'A'}, {'B1'}):
        return dict(clip=name, source=group, domain=domain, scope='other_or_mixed', status='out_of_scope')
    scope = 'fight' if classes == {'B1'} else 'normal'
    row = dict(clip=name, source=group, domain=domain, scope=scope)
    try:
        duration, fps, audio_duration = media_properties(video)
    except (subprocess.SubprocessError, ValueError, KeyError, StopIteration, ZeroDivisionError) as error:
        return dict(row, status='metadata_unreadable', reason=type(error).__name__)
    row.update(video_seconds=duration, video_fps=fps, audio_seconds=audio_duration)
    intervals = annotations.get(name)
    if (scope == 'fight' and not intervals) or (scope == 'normal' and intervals):
        return dict(row, status='label_or_interval_conflict')
    if abs(fps-24.) > .05:
        return dict(row, status='nonstandard_video_fps')
    if audio_duration <= 0:
        return dict(row, status='no_audio_stream')
    if scope == 'normal':
        return dict(row, status='candidate' if min(duration, audio_duration) >= 8. else 'insufficient_context')
    onset, end = intervals[0]
    onset_s = onset/24.
    if intervals[-1][1]/24. > duration+.12:
        return dict(row, status='annotation_beyond_video')
    enough = (onset_s >= 6.5 and min(duration, audio_duration) >= onset_s+1.5 and (end-onset)/24. >= 1.5)
    return dict(row, publisher_onset_s=onset_s, status='candidate' if enough else 'insufficient_context')


def audit(root, output):
    annotations_path = root/'annotation'/'annotations.txt'
    annotations = annotation_frames(annotations_path)
    videos = sorted((root/'Videos').glob('*.mp4'))
    if not videos:
        raise ValueError('No local XD-Violence test MP4 files')
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda video: audit_one(video, annotations), videos))
    candidates = [row for row in rows if row['status'] == 'candidate']
    categories = ('fight', 'normal')
    fields = ('clip', 'source', 'domain', 'scope', 'status', 'reason', 'video_seconds',
        'video_fps', 'audio_seconds', 'publisher_onset_s')
    write_csv(output/'inventory.csv', rows, fields)
    report = dict(local_video_files=len(videos), annotation_rows=len(annotations),
        annotation_sha256=sha256(annotations_path), publisher_partition='test_evaluation_only',
        status_counts=dict(Counter(row['status'] for row in rows)),
        candidate_clips={scope: sum(row['scope'] == scope for row in candidates) for scope in categories},
        candidate_source_groups={scope: len({row['source'] for row in candidates if row['scope'] == scope}) for scope in categories},
        candidate_online_sources={scope: len({row['source'] for row in candidates if row['scope'] == scope
            and row['domain'] == 'online_source'}) for scope in categories},
        camera_source_verified=False, cross_dataset_duplicate_screen_complete=False,
        audio_content_decoded=False, new_ground_truth_created=False)
    write_json(output/'summary.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/dataset/XD-Violence'))
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    audit(options.root, options.output)
