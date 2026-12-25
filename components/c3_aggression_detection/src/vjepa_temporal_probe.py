"""Development-only ablation of causal embedding changes and crop position."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.fight_system_policy import within_source_onset_ranking
from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked
from src.vjepa_contact_probe import choose_threshold, fitted_head, forecasts, load_features


REFERENCE_MIN_S = .8
REFERENCE_MAX_S = 1.6
REFERENCE_PREFERRED_S = 1.2
ENCODER_FIELDS = ('model', 'upstream_rev', 'weights_sha256', 'device', 'crop_size', 'algorithm', 'checkpoint_format')


def causal_pairs(records, indices):
    current, prior, deltas = [], [], []
    epsilon = 1.e-6
    for position, index in enumerate(indices):
        now = records[index]
        candidates = []
        for previous in range(position-1, -1, -1):
            row = records[indices[previous]]
            gap = now['t_s']-row['t_s']
            if row['segment_id'] != now['segment_id'] or gap > REFERENCE_MAX_S+epsilon:
                break
            if REFERENCE_MIN_S-epsilon <= gap:
                candidates.append((abs(gap-REFERENCE_PREFERRED_S), previous, gap))
        if candidates:
            _, previous, lag = min(candidates)
            current.append(position)
            prior.append(previous)
            deltas.append(lag)
    return np.asarray(current, np.int64), np.asarray(prior, np.int64), np.asarray(deltas, np.float32)


def table_for(context, directory, receipt):
    indices, values = load_features(context, directory, receipt)
    pairs, references, gaps = causal_pairs(context['records'], indices)
    indices = indices[pairs]
    recent = values[pairs]
    change = (recent-values[references])/gaps[:, None]
    position = np.asarray([context['records'][index]['t_s']-context['start'] for index in indices], np.float32)
    return indices, dict(recent=recent, change=change, recent_plus_change=np.concatenate((recent, change), axis=1),
        clip_position=position[:, None])


def compare(args):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    if (manifest['schema'] != 'c3_vjepa_contact_input_v1' or receipt['model'] != 'V-JEPA 2.1 ViT-B/16'
            or receipt['input_manifest_sha256'] != sha256(args.manifest)
            or manifest['locked_manifest_sha256'] != sha256(args.locked)):
        raise ValueError('Expected the original source-locked manifest and its exact cached V-JEPA embeddings')
    locked = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == 'train'}
    fit, dev = ([context for context in manifest['contexts'] if context['role'] == role] for role in ('fit', 'dev'))
    selected = fit+dev
    if (not fit or not dev or len({x['video_id'] for x in selected}) != len(selected)
            or {x['group'] for x in fit} & {x['group'] for x in dev}
            or any(x['video_id'] not in locked or locked[x['video_id']]['leakage_group'] != x['group'] for x in selected)):
        raise ValueError('Ablation requires separate fitting and development groups from locked UBI training')
    tables = {context['video_id']: table_for(context, args.features, receipt) for context in selected}
    results = {}
    for mode in ('recent', 'change', 'recent_plus_change', 'clip_position'):
        def paired_features(context, directory, provenance):
            indices, representations = tables[context['video_id']]
            return indices, representations[mode]

        model, counts = fitted_head(fit, args.features, receipt, feature_loader=paired_features,
            rank_weight=args.rank_weight)
        scores = forecasts(dev, model, args.features, receipt, feature_loader=paired_features)
        threshold, reference, chosen = choose_threshold(dev, scores, manifest['baseline_threshold'])
        results[mode] = dict(fit_counts=counts, threshold=threshold, results=chosen,
            paired_window_ranking=within_source_onset_ranking(dev, scores) if mode != 'clip_position' else None)
        if args.freeze and mode == 'recent_plus_change':
            if threshold > 1. or not chosen['contact_hits']:
                raise ValueError('The selected research model did not qualify for a frozen replay')
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out/'temporal_readout.pt').open('xb') as handle:
                torch.save(dict(schema='c3_temporal_frozen_v1', mode=mode, state=model.state_dict(), threshold=threshold,
                    development_hits=chosen['contact_hits'], locked_manifest_sha256=manifest['locked_manifest_sha256'],
                    train_manifest_sha256=sha256(args.manifest), train_encoding_sha256=sha256(args.features/'encoding.json'),
                    encoder={key: receipt[key] for key in ENCODER_FIELDS},
                    development_groups=sorted({context['group'] for context in selected}),
                    rank_weight=args.rank_weight, lag_s=[REFERENCE_MIN_S,REFERENCE_PREFERRED_S,REFERENCE_MAX_S]), handle)
        print(mode, threshold, chosen['contact_hits'], chosen['negative_false_alarms'], chosen['off_window_warnings'], flush=True)
    write_json(args.out/'development_ablation.json', dict(endpoint='Weak published UBI onset 1–3 seconds ahead',
        fit_sources=len(fit), development_sources=len(dev), reference_lag_s=[REFERENCE_MIN_S,REFERENCE_MAX_S],
        development_reference=reference, models=results, public_ubi_test_sources_read=0,
        redid_scored=False, manifest_sha256=sha256(args.manifest), encoding_sha256=sha256(args.features/'encoding.json'),
        caveat='Clip position is a shortcut control. Published fight-onset-based crops can correlate with target timing.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true', help='Save the recent-plus-change research policy before replay')
    parser.add_argument('--rank-weight', type=float, choices=(0., .1), default=0.)
    torch.set_num_threads(2)
    compare(parser.parse_args())
