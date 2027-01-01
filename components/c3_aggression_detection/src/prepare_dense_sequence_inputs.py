"""Densify only existing fitting contexts for a source-safe recurrent AI pilot."""

import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path

import numpy as np

from src.contact_gpu_inputs import archive_context
from src.early_onset_cohort import load_index
from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked
from src.pose_sequences import load_cache


def select_fit(contexts, per_class):
    ordered = sorted((c for c in contexts if c['role'] == 'fit'),
        key=lambda c: hash_bytes(('dense-gru-v1:'+c['video_id']).encode()).digest())
    chosen, groups = [], set()
    for positive in (True, False):
        count = 0
        for context in ordered:
            if context['group'] in groups or (context['onset'] is not None) != positive:
                continue
            if positive and context['onset']-context['start'] < 6.5:
                continue
            chosen.append(context)
            groups.add(context['group'])
            count += 1
            if count == per_class:
                break
        if count != per_class:
            raise ValueError('Insufficient fitting-only contexts with adequate prehistory')
    return chosen


def prepare(args):
    original = json.loads(args.manifest.read_text())
    if original['locked_manifest_sha256'] != sha256(args.locked):
        raise ValueError('Original source split has changed')
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == 'train'}
    entries = load_index(args.pose_index, sha256(args.locked), rows, 'train')
    selected = select_fit(original['contexts'], args.per_class)
    if any(c['video_id'] not in rows or rows[c['video_id']]['leakage_group'] != c['group'] for c in selected):
        raise ValueError('Dense fitting cannot use validation/test sources')
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'plan.json', dict(original_input_sha256=sha256(args.manifest),
        pose_index_sha256=sha256(args.pose_index), requested_per_class=args.per_class,
        selected=[dict(video_id=c['video_id'], group=c['group'], onset=c['onset']) for c in selected],
        label_status='Existing weak publisher-onset targets; no new annotations', test_sources_used=0))
    rgb = args.out/'rgb'
    rgb.mkdir()
    dense = []
    for context in selected:
        key = context['video_id']
        entry, source = entries[key], rows[key]
        if sha256(entry['path']) != entry['cache_sha256']:
            raise ValueError('Original pose cache changed')
        arrays, metadata = load_cache(entry['path'])
        if metadata['source_sha256'] != source['content_sha256']:
            raise ValueError('Cached source identity changed')
        records = []
        for row in context['records']:
            position = int(np.argmin(np.abs(arrays['t']-row['t_s'])))
            if abs(arrays['t'][position]-row['t_s']) > 1.e-6 or arrays['segment_id'][position] != row['segment_id']:
                raise ValueError('Decision record does not match its original frame timeline')
            records.append(dict(row, source_frame_number=int(arrays['frame_index'][position])))
        archive_context(rgb, {key: 'dense_fitting_export'}, source, entry, arrays, metadata, records)
        dense.append(dict(context, rgb_sha256=sha256(rgb/f'{key}.npz')))
        print('Dense causal input', key, len(records), flush=True)
    write_json(args.out/'benchmark.json', dict(original, contexts=dense, external_labels={},
        purpose='Dense fitting only; original development/diagnostic caches remain separate',
        dense_plan_sha256=sha256(args.out/'plan.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json'))
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--pose-index', type=Path, default=Path('outputs/data_quality_v1/train_index.json'))
    parser.add_argument('--per-class', type=int, default=16)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error('Use a positive per-class source count')
    prepare(args)
