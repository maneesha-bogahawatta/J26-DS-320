"""Reuse the frozen RGB experiment and add labeled active-fight windows."""

import json
from pathlib import Path

import numpy as np
import torch

from src.advanced_data import weak_targets
from src.early_onset_cohort import load_index
from src.early_onset_experiment import collect
from src.foundation_io import sha256
from src.lock_splits import load_locked
from src.rgb_onset_features import FrozenVideoFeatures, clip_plan
from src.rgb_onset_pilot import CHECKPOINT_SCHEMA, STEP_S, model_and_provenance, sampled_fit_indices


def active_fit_indices(records, plans, intervals, count=4):
    eligible = []
    for index, (record, clip) in enumerate(zip(records, plans, strict=True)):
        targets, masks = weak_targets(record['t_s'], intervals)
        if clip is not None and masks[1] and targets[1]:
            eligible.append(index)
    return {eligible[index] for index in np.unique(np.linspace(0, len(eligible)-1,
        min(len(eligible), count)).round().astype(int))} if eligible else set()


def load_base(args):
    model, pose, baseline, encoder, provenance = model_and_provenance(args)
    rgb_path = Path(args.run)/'fit/rgb_readouts.pt'
    rgb = torch.load(rgb_path, map_location='cpu', weights_only=True)
    if rgb['schema'] != CHECKPOINT_SCHEMA or rgb['provenance'] != provenance:
        raise ValueError('RGB experiment and runtime dependencies differ')
    provenance['rgb_readout_sha256'] = sha256(rgb_path)
    return model, pose, baseline, encoder, rgb, provenance


def collect_dataset(args, dependencies, index, split):
    model, pose, _, encoder, _, provenance = dependencies
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == split}
    entries = load_index(index, provenance['locked_manifest_sha256'], rows, split)
    roles = pose['protocol']['roles'] if split == 'train' else {key: 'val' for key in entries}
    intervals = {key: json.loads(rows[key]['intervals']) for key in entries}
    extras = None
    if split == 'train':
        if set(roles) != set(entries) or sha256(index) != pose['protocol']['train_index_sha256']:
            raise ValueError('Training index differs from the preserved fit/development split')
        extras = FrozenVideoFeatures(args.encoder_weights, args.device, Path(args.out)/'active_features')

    def attach(source, entry, arrays, meta, records):
        key = source['video_id']
        if roles[key] != 'fit':
            encoder(source, entry, arrays, meta, records)
            return
        plan = clip_plan(arrays, meta, records)
        encoder(source, entry, arrays, meta, records, allowed=sampled_fit_indices(source, records, plan))
        missing_positive = {index for index in active_fit_indices(records, plan, intervals[key]) if 'rgb' not in records[index]}
        if missing_positive:
            extras(source, entry, arrays, meta, records, allowed=missing_positive)

    contexts = collect(model, rows, entries, roles, pose['feature_contract'], step_s=STEP_S, attach_features=attach)
    for context in contexts:
        context['intervals'] = intervals[context['video_id']]
    return contexts
