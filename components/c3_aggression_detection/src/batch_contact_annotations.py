"""Export publisher labels and run the existing causal cue proposer on UBI development footage."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from src.auto_annotate_precursors_v4 import CausalPoseV4, scan_video
from src.early_onset_cohort import first_onset, load_index
from src.fetch_redid_sample import ANNOTATION_URL, VIDEO_URL
from src.foundation_io import read_csv, sha256, video_id, write_csv, write_json
from src.lock_splits import load_locked
from src.pose_sequences import load_cache


INDICES = ('outputs/data_quality_v1/train_index.json', 'outputs/data_quality_v1/val_index.json',
    'outputs/early_onset_ubi_v1/fresh_validation/val_index.json', 'outputs/fight_system_v1/extra_cohort/val_index.json')
WINDOW_S = 5.


def export_redid(archive_path, video_folder, out, timebases=None):
    receipt = json.loads((video_folder/'download.json').read_text())
    digest = sha256(archive_path)
    if receipt['annotation_sha256'] != digest:
        raise ValueError('Re-DID annotation hash differs from the download receipt')
    fps_by_key = {}
    expected_contacts = {}
    if timebases:
        saved = json.loads(timebases.read_text())
        if saved['source_url'] != VIDEO_URL or saved['archive_etag'] != receipt['archive_etag']:
            raise ValueError('Re-DID timebases differ from the official media archive receipt')
        for key, header in saved['timebases'].items():
            fps_by_key[key] = (header['fps_numerator']/header['fps_denominator'], header['frame_count'])
    for member in receipt['members']:
        relative = Path(member['file'])
        if relative.name != member['file']:
            raise ValueError('Unexpected media name in Re-DID receipt')
        path = video_folder/relative
        if sha256(path) != member['sha256']:
            raise ValueError(f'Source changed: {path}')
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        if math.isfinite(fps) and fps > 0 and frame_count > 0:
            expected_contacts[path.stem] = member['first_contact_frame']
            header = fps_by_key.get(path.stem)
            if header and (abs(header[0]-fps) > .05 or header[1] != frame_count):
                raise ValueError(f'AVI header and local video metadata differ: {path}')
            if not header:
                fps_by_key[path.stem] = (fps, frame_count)
    sources, intervals = [], []
    with ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            if not re.fullmatch(r'(pos|dancing)_\d{3}_small_act\.txt', Path(name).name):
                continue
            source = Path(name).stem.removesuffix('_act')
            rows = []
            for line in archive.read(name).decode('ascii').splitlines():
                a, b, person_a, label, person_b = line.split()
                a, b = int(a), int(b)
                if not 0 <= a < b or label not in ('fight', 'separating', 'dancing'):
                    raise ValueError(f'Invalid publisher interval in {name}')
                rows.append(dict(source=source, label=label, start_frame=a, end_frame=b,
                    person_a=int(person_a), person_b=int(person_b), publisher_entry=name,
                    evidence='publisher_first_contact_boundary' if label == 'fight' else 'publisher_activity_interval'))
            contact = min((row['start_frame'] for row in rows if row['label'] == 'fight'), default=None)
            metadata = fps_by_key.get(source)
            fps = metadata[0] if metadata else None
            expected = expected_contacts.get(source, contact)
            if metadata and (contact is None or contact != expected or contact >= metadata[1]):
                raise ValueError(f'Contact frame does not match local media receipt: {source}')
            for row in rows:
                in_bounds = metadata and row['end_frame'] <= metadata[1]
                row.update(fps=fps, start_s=row['start_frame']/fps if in_bounds else None,
                    end_s=row['end_frame']/fps if in_bounds else None)
            intervals.extend(rows)
            sources.append(dict(source=source, interval_count=len(rows), first_contact_frame=contact,
                first_contact_s=contact/fps if fps and contact is not None else None,
                timebase_available=fps is not None, role='external_benchmark', publisher_entry=name))
    if len(sources) != 59 or sum(row['first_contact_frame'] is not None for row in sources) != 30:
        raise ValueError('Expected the complete official fight and dancing annotation archive')
    write_csv(out/'redid_publisher_intervals.csv', intervals)
    write_csv(out/'redid_publisher_sources.csv', sources)
    return dict(sources=len(sources), contact_sources=sum(row['first_contact_frame'] is not None for row in sources),
        sources_with_checked_fps=len(fps_by_key), intervals=dict(Counter(row['label'] for row in intervals)),
        source_sha256=digest, source_url=ANNOTATION_URL,
        avi_timebases_sha256=sha256(timebases) if timebases else None)


def bounded_alerts(alerts, start, end):
    return [event for event in alerts if start-1e-6 <= event['evidence_start_s'] <= event['alert_s'] < end]


def scan_cache(arrays, start, end):
    detector = CausalPoseV4()
    frames = 0
    for i in np.flatnonzero((arrays['t'] >= start) & (arrays['t'] < end)):
        t = float(arrays['t'][i])
        begin, finish = arrays['frame_offsets'][i:i+2]
        people = []
        for j in range(begin, finish):
            left, top, right, bottom = arrays['boxes'][j]
            visible_confidence = np.where(arrays['observed'][j], arrays['raw_confidence'][j], 0.)
            people.append(dict(id=int(arrays['track_ids'][j]), center=((left+right)/2, (top+bottom)/2),
                height=bottom-top, xy=arrays['raw_keypoints'][j, :, :2], conf=visible_confidence))
        detector.update(people, t, scene_cut=bool(arrays['scene_cut'][i]))
        frames += 1
    return dict(v4_alerts=detector.gate.alerts, sampled_frames=frames, pair_samples=detector.pair_samples)


def evidence(row, start, end, archive, cache):
    key = row['video_id']
    if archive and not archive['v4_error'] and archive['v4_status'] in ('proposal', 'no_proposal'):
        alerts = bounded_alerts(json.loads(archive['v4_alerts']), start, end)
        return dict(method='prior_v4_scan', proposals=alerts, sampled_frames=int(archive['v4_sampled_frames']),
            pair_samples=None)
    if cache:
        path = Path(cache['path'])
        if sha256(path) != cache['cache_sha256']:
            raise ValueError(f'Pose cache changed for {key}')
        arrays, meta = load_cache(path)
        if meta['video_id'] != key or meta['source_sha256'] != row['content_sha256']:
            raise ValueError(f'Wrong pose cache for {key}')
        if meta['extracted_start_s'] <= start + .08 and meta['extracted_end_s'] >= end - .08:
            result = scan_cache(arrays, start, end)
            return dict(method='v4_on_existing_raw_pose_cache', cache_sha256=cache['cache_sha256'],
                proposals=bounded_alerts(result['v4_alerts'], start, end), sampled_frames=result['sampled_frames'],
                pair_samples=result['pair_samples'])
    if sha256(row['video']) != row['content_sha256']:
        raise ValueError(f'Source changed before scan: {key}')
    result = scan_video(row['video'], start_s=start, end_s=end, device='cpu')
    return dict(method='new_v4_video_scan', proposals=bounded_alerts(result['v4_alerts'], start, end),
        sampled_frames=result['sampled_frames'], pair_samples=result['pair_samples'])


def export_ubi(locked, previous, controls, out):
    rows = {r['video_id']: r for r in load_locked(locked) if r['split'] in ('train', 'val')}
    cached_entries = {}
    for index in INDICES:
        split = 'train' if Path(index).name == 'train_index.json' else 'val'
        cached_entries.update(load_index(index, sha256(locked), rows, split))
    previous_fights = {video_id(r['video']): r for r in read_csv(previous) if video_id(r['video']) in rows}
    previous_controls = {video_id(r['video']): r for r in read_csv(controls) if video_id(r['video']) in rows}
    publisher, candidates = [], []
    for key, row in sorted(rows.items()):
        onset = first_onset(row)
        conflict = onset is None and key.startswith('f_')
        label = 'weak_label_conflict' if conflict else ('weak_fight_intervals' if onset is not None else 'weak_no_fight_recording')
        publisher.append(dict(source=key, split=row['split'], label=label, publisher_intervals_s=row['intervals'],
            publisher_onset_s=onset, independently_verified_contact_s=None, source_sha256=row['content_sha256']))
        status = 'conflicting_weak_label' if conflict else 'publisher_no_fight_only'
        result = dict(source=key, split=row['split'], status=status, annotation_status='provisional_automated',
            eligible_for_fitting=False, eligible_for_verified_evaluation=False, contact_s=None, proposals=[])
        if onset is not None and onset <= 1.:
            result['status'] = 'insufficient_prehistory_for_1_to_3_s'
        elif onset is not None or (not conflict and key in previous_controls):
            prior = previous_fights.get(key) if onset is not None else previous_controls[key]
            if prior and Path(prior['video']).resolve() != Path(row['video']).resolve():
                prior = None
            if onset is not None:
                if prior and abs(float(prior['fight_onset_s'])-onset) > 1e-5:
                    prior = None
                start, end = max(0., onset-WINDOW_S), onset
            else:
                control = previous_controls[key]
                start, end = float(control['control_window_start_s']), float(control['control_window_end_s'])
                if not 0 <= start < end <= float(row['duration_s']) + .1:
                    candidates.append(dict(result, status='invalid_prior_control_context'))
                    continue
            result['scanned_range_s'] = [start, end]
            try:
                result.update(evidence(row, start, end, prior, cached_entries.get(key)))
                result['status'] = ('cue_proposed' if result['proposals'] else 'insufficient_pair_evidence'
                    if result['pair_samples'] == 0 else 'no_cue_proposed')
            except (ValueError, OSError, RuntimeError) as error:
                result.update(status='scan_error', error=str(error))
            print(f"{key}: {result['status']} ({result.get('method', 'no scan')})", flush=True)
        candidates.append(result)
    write_csv(out/'ubi_publisher_labels.csv', publisher)
    write_json(out/'ubi_provisional_cues.json', dict(records=candidates, locked_manifest_sha256=sha256(locked),
        prior_fight_scan_sha256=sha256(previous), prior_control_scan_sha256=sha256(controls),
        method='Existing v4 observed-pose motion and approach heuristic. Proposals are not contact labels.'))
    write_csv(out/'ubi_provisional_index.csv', [dict(source=r['source'], split=r['split'], status=r['status'],
        method=r.get('method'), candidate_count=len(r['proposals']), candidate_times_s=json.dumps([a['alert_s'] for a in r['proposals']]))
        for r in candidates])
    return dict(development_sources=len(rows), publisher_labels=dict(Counter(item['label'] for item in publisher)),
        outcomes=dict(Counter(item['status'] for item in candidates)),
        methods=dict(Counter(item['method'] for item in candidates if 'method' in item)),
        proposal_events=sum(len(item['proposals']) for item in candidates),
        locked_test_sources_processed=0, independently_verified_labels_created=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--redid-annotations', type=Path, default=Path('outputs/first_contact_v1/redid_small_actions.zip'))
    parser.add_argument('--redid-videos', type=Path, default=Path('outputs/first_contact_v1/redid'))
    parser.add_argument('--redid-timebases', type=Path)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--prior-fights', type=Path, default=Path('outputs/v4_evaluation/fight_candidates_v4.csv'))
    parser.add_argument('--prior-controls', type=Path, default=Path('outputs/v4_evaluation/no_fight_control_results_v4.csv'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ['YOLO_CONFIG_DIR'] = str((args.out/'.ultralytics').resolve())
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    torch.set_num_threads(4)
    redid = export_redid(args.redid_annotations, args.redid_videos, args.out, args.redid_timebases)
    ubi = export_ubi(args.locked, args.prior_fights, args.prior_controls, args.out)
    write_json(args.out/'summary.json', dict(redid=redid, ubi=ubi, new_human_annotations=0))
