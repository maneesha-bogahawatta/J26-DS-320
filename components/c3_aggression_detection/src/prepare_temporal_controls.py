"""Prepare a fixed set of fresh UBI no-fight windows for frozen-policy replay."""

import argparse
from hashlib import sha256 as hash_bytes
import json
import math
from pathlib import Path

import torch

from src.compare_first_contact import CHECKPOINT, LOCKED, POSE_MODEL, STEP_S, baseline
from src.contact_gpu_inputs import archive_context, compact
from src.early_onset_experiment import collect
from src.foundation_io import read_csv, sha256, video_id, write_json
from src.lock_splits import load_locked
from src.pose_sequences import extract_video


def choose_sources(rows, excluded, count, window_s):
    candidates = sorted((row for row in rows if row['split'] == 'val' and row['annotation_status'] == 'weak'
        and not row['video_id'].startswith('f_') and not json.loads(row['intervals'])
        and float(row['duration_s']) >= window_s+2.),
        key=lambda row: hash_bytes(f"c3-controls-v1:{row['video_id']}".encode()).digest())
    selected = []
    used = set(excluded)
    for row in candidates:
        if row['leakage_group'] in used:
            continue
        start = (float(row['duration_s'])-window_s)/2.
        selected.append((row, start, start+window_s))
        used.add(row['leakage_group'])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f'Only {len(selected)} eligible unused source groups remain')
    return selected


def prepare(args):
    original = json.loads(args.previous.read_text())
    locked_hash = sha256(args.locked)
    if original['schema'] != 'c3_vjepa_contact_input_v1' or original['locked_manifest_sha256'] != locked_hash:
        raise ValueError('Previous benchmark does not match the locked UBI corpus')
    all_rows = load_locked(args.locked)
    groups = {row['video_id']: row['leakage_group'] for row in all_rows}
    excluded = {context['group'] for context in original['contexts']}
    for item in read_csv(args.previous_controls):
        key = video_id(item['video'])
        if key in groups:
            excluded.add(groups[key])
    excluded_inputs = {}
    for path in getattr(args, 'exclude_manifest', []):
        data = json.loads(path.read_text())
        if data.get('locked_manifest_sha256') != locked_hash:
            raise ValueError('Additional exclusion manifest has different split provenance')
        excluded.update(context['group'] for context in data['contexts'])
        excluded_inputs[str(path)] = sha256(path)
    for path in getattr(args, 'exclude_index', []):
        data = json.loads(path.read_text())
        if data.get('locked_manifest_sha256') != locked_hash or any(key not in groups for key in data['entries']):
            raise ValueError('Additional exclusion index has different source provenance')
        excluded.update(groups[key] for key in data['entries'])
        excluded_inputs[str(path)] = sha256(path)
    jobs = choose_sources(all_rows, excluded, args.sources, args.seconds)

    args.out.mkdir(parents=True, exist_ok=True)
    model, current = baseline(args.locked, args.checkpoint, args.pose_model)
    write_json(args.out/'control_roster.json', dict(sampling='One center window per unused UBI val source group in stable hash order',
        previous_manifest_sha256=sha256(args.previous), previous_control_sha256=sha256(args.previous_controls),
        additional_exclusion_hashes=excluded_inputs,
        frozen_policies={str(path): sha256(path) for path in getattr(args, 'policy', [])},
        windows=[dict(source=row['video_id'], group=row['leakage_group'], start_s=start, end_s=end)
            for row, start, end in jobs]))
    rows, entries = {}, {}
    for row, start, end in jobs:
        key = row['video_id']
        path, meta = extract_video(row, args.out/'pose', start=start, end=end)
        if meta['source_sha256'] != row['content_sha256']:
            raise ValueError(f'Source changed during collection: {key}')
        rows[key] = row
        entries[key] = dict(path=str(path), cache_sha256=sha256(path), source_sha256=meta['source_sha256'])
        print(f'Prepared {key}: {meta["extracted_end_s"]-meta["extracted_start_s"]:.1f} s', flush=True)

    rgb = args.out/'rgb'
    rgb.mkdir(exist_ok=False)
    roles = dict.fromkeys(rows, 'external_evaluation')

    def attach(source, entry, arrays, metadata, records):
        archive_context(rgb, roles, source, entry, arrays, metadata, records)

    contexts = collect(model, rows, entries, roles, current['feature_contract'], step_s=STEP_S,
        attach_features=attach, inference_only=True)
    labels = {key: dict(contact_s=None, kind='fresh_ubi_no_fight_window') for key in rows}
    write_json(args.out/'benchmark.json', dict(schema='c3_vjepa_contact_input_v1',
        locked_manifest_sha256=locked_hash, checkpoint_sha256=sha256(args.checkpoint),
        baseline_threshold=current['thresholds'][0], external_labels=labels,
        external_protocol='Fresh publisher no-fight UBI validation windows; bounded replay, not continuous CCTV population exposure',
        contexts=[compact(context, rgb) for context in contexts]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--previous-controls', type=Path, default=Path('outputs/v4_evaluation/no_fight_control_results_v4.csv'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path(LOCKED))
    parser.add_argument('--checkpoint', type=Path, default=Path(CHECKPOINT))
    parser.add_argument('--pose-model', type=Path, default=Path(POSE_MODEL))
    parser.add_argument('--sources', type=int, default=12)
    parser.add_argument('--seconds', type=float, default=40.)
    parser.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    parser.add_argument('--exclude-index', type=Path, action='append', default=[])
    parser.add_argument('--policy', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.sources <= 0 or not math.isfinite(args.seconds) or args.seconds < 8.:
        parser.error('Specify a positive source count and a finite window length of at least eight seconds')
    torch.set_num_threads(4)
    prepare(args)
