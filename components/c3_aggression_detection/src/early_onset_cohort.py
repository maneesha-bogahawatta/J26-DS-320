"""Prepare source-separated UBI validation contexts using publisher timestamps."""

import argparse
import hashlib
import json
from pathlib import Path

from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked
from src.pose_sequences import CACHE_SCHEMA, extract_video


def first_onset(row):
    intervals = json.loads(row['intervals'])
    return min((float(start) for start, _ in intervals), default=None)


def load_index(path, locked_hash, rows, split):
    index = json.loads(Path(path).read_text(encoding='utf-8'))
    if index['schema'] != CACHE_SCHEMA or index['locked_manifest_sha256'] != locked_hash:
        raise ValueError('Pose cache index differs from locked split metadata')
    for key, entry in index['entries'].items():
        if key not in rows or rows[key]['split'] != split or rows[key]['content_sha256'] != entry['source_sha256']:
            raise ValueError(f'Wrong-source or wrong-split {split} cache: {key}')
    return index['entries']


def fresh_contexts(rows, excluded, per_class, *, minimum_prehistory=6.5):
    order = sorted(rows.values(), key=lambda row: hashlib.sha256(f"731:{row['video_id']}".encode()).digest())
    jobs = []
    available_groups = set(excluded)
    for positive in (True, False):
        count = 0
        for row in order:
            if row['split'] != 'val' or label_conflict(row) or row['leakage_group'] in available_groups:
                continue
            onset = first_onset(row)
            duration = float(row['duration_s'])
            if (onset is not None) != positive or duration < 8.:
                continue
            if positive and not minimum_prehistory <= onset <= duration-1.5:
                continue
            start = max(0., onset-6.5) if positive else (duration-8.)/2.
            jobs.append(dict(video_id=row['video_id'], onset_s=onset, start_s=start, end_s=start+8.))
            available_groups.add(row['leakage_group'])
            count += 1
            if count == per_class:
                break
    return jobs


def label_conflict(row):
    onset = first_onset(row)
    fight_named = row['video_id'].startswith('f_')
    return row['annotation_status'] != 'weak' or (onset is None and fight_named)


def prepare(locked, historical, out_dir, per_class, *, exclude_indices=(), minimum_prehistory=6.5):
    rows = {row['video_id']: row for row in load_locked(locked) if row['split'] == 'val'}
    locked_hash = sha256(locked)
    history = load_index(historical, locked_hash, rows, 'val')
    excluded = {rows[key]['leakage_group'] for key in history}
    for index in exclude_indices:
        excluded.update(rows[key]['leakage_group'] for key in load_index(index, locked_hash, rows, 'val'))
    jobs = fresh_contexts(rows, excluded, per_class, minimum_prehistory=minimum_prehistory)
    output = Path(out_dir)
    write_json(output/'plan.json', dict(jobs=jobs, locked_manifest_sha256=locked_hash,
        historical_index_sha256=sha256(historical), seed=731, requested_per_class=per_class,
        additional_excluded_index_hashes=[sha256(index) for index in exclude_indices],
        minimum_prehistory_s=minimum_prehistory))
    entries = {}
    for job in jobs:
        key = job['video_id']
        print(f'Extracting validation context {key}', flush=True)
        cache, metadata = extract_video(rows[key], output/'pose', start=job['start_s'], end=job['end_s'])
        entries[key] = dict(path=str(cache.resolve()), cache_sha256=sha256(cache), source_sha256=metadata['source_sha256'])
    write_json(output/'val_index.json', dict(schema=CACHE_SCHEMA, locked_manifest_sha256=locked_hash, entries=entries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--locked', default='data/foundation/v1/ubi_locked.csv')
    parser.add_argument('--historical', default='data/pose_cache/advanced_v1/val_index.json')
    parser.add_argument('--per-class', type=int, default=8)
    parser.add_argument('--exclude-index', action='append', default=[])
    parser.add_argument('--minimum-prehistory', type=float, default=6.5)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error('Choose at least one context per class')
    if not 4.25 <= args.minimum_prehistory <= 6.5:
        parser.error('Minimum prehistory must be between 4.25 and 6.5 seconds')
    prepare(args.locked, args.historical, args.out_dir, args.per_class,
        exclude_indices=args.exclude_index, minimum_prehistory=args.minimum_prehistory)
