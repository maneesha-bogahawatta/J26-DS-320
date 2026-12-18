"""Compare RGB and pose features for 1–3 second UBI publisher-onset warnings."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from src.advanced_experiment import SCHEMA, build_model, metrics
from src.diagnose_stgcn import ranking
from src.early_onset_cohort import first_onset, load_index
from src.early_onset_experiment import (
    VARIANT, collect, fit_readout, notification_summary, onset_target, replay, select, training_arrays,
)
from src.foundation_io import sha256, write_csv, write_json
from src.kinematic_model import FEATURE_DIM
from src.lock_splits import load_locked
from src.rgb_onset_features import FrozenVideoFeatures, RGB_DIM, clip_plan


STEP_S = .4
FIT_PER_LABEL = 5
RGB_MODES = ('rgb', 'rgb_pose')
CHECKPOINT_SCHEMA = 'c3_rgb_onset_mc3_v1'


class LinearReadout(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dimensions))
        self.register_buffer('scale', torch.ones(dimensions))
        self.readout = nn.Linear(dimensions, 1)

    def normalized_features(self, features):
        return ((features-self.mean)/self.scale).clamp(-5., 5.)

    def forward(self, features):
        return self.readout(self.normalized_features(features)).squeeze(1)


def sampled_fit_indices(source, records, plan):
    groups = {0: [], 1: []}
    for index, (record, frames) in enumerate(zip(records, plan, strict=True)):
        if frames is None:
            continue
        target = onset_target(record['t_s'], first_onset(source), float(source['duration_s']), training=True)
        if target is not None:
            groups[target].append(index)
    return {indices[pos] for indices in groups.values() if indices
        for pos in np.unique(np.linspace(0, len(indices)-1, min(FIT_PER_LABEL, len(indices))).round().astype(int))}


def extract_contexts(args, pose_model, pose_checkpoint, encoder, split, index, output):
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == split}
    entries = load_index(index, sha256(args.locked), rows, split)
    roles = pose_checkpoint['protocol']['roles'] if split == 'train' else {key: 'val' for key in entries}
    if split == 'train':
        by_group = {}
        if set(roles) != set(entries):
            raise ValueError('Training cache roster differs from the existing source-separated fit/dev roles')
        for key, role in roles.items():
            if role not in ('fit', 'dev') or by_group.setdefault(rows[key]['leakage_group'], role) != role:
                raise ValueError('Fitting and development sources must remain separate')

    def attach(source, entry, arrays, metadata, records):
        mask = None
        if roles[source['video_id']] == 'fit':
            mask = sampled_fit_indices(source, records, clip_plan(arrays, metadata, records))
        encoder(source, entry, arrays, metadata, records, allowed=mask)

    contexts = collect(pose_model, rows, entries, roles, pose_checkpoint['feature_contract'],
        step_s=STEP_S, attach_features=attach)
    write_json(output/'sources.json', dict(split=split, index_sha256=sha256(index),
        contexts=[{key: value for key, value in context.items() if key != 'records'} for context in contexts]))
    return contexts


def mode_features(record, mode):
    rgb = record.get('rgb')
    if rgb is None or mode == 'rgb':
        return rgb
    pose = record.get('features')
    if pose is None:
        pose = np.zeros(FEATURE_DIM+1, np.float32)
    return np.concatenate((rgb, pose, np.array([float(record['valid_pose'])], dtype=np.float32)))


def modality_timeline(contexts, mode):
    result = []
    for context in contexts:
        records = []
        for record in context['records']:
            features = mode_features(record, mode) if mode in RGB_MODES else record.get('features')
            records.append(dict(t_s=record['t_s'], source_frame_number=record['source_frame_number'],
                segment_id=record['segment_id'], valid_pose=features is not None,
                features=features, baseline=record.get('baseline')))
        result.append(dict(context, records=records))
    return result


def scores(contexts, mode, model):
    results = []
    with torch.inference_mode():
        for context in contexts:
            records = context['records']
            visible = [r for r in records if r['valid_pose']]
            if mode == 'current':
                values = [float(r['baseline'][0]) for r in visible]
            elif visible:
                values = model(torch.from_numpy(np.stack([r['features'] for r in visible]))).sigmoid().tolist()
            else:
                values = []
            available = iter(values)
            results.append([(next(available), 0.) if r['valid_pose'] else None for r in records])
    return results


def pose_logits(model, features):
    return model.onset_logit(features)


def model_and_provenance(args):
    locked_hash = sha256(args.locked)
    pose_checkpoint = torch.load(args.pose, map_location='cpu', weights_only=True)
    baseline = torch.load(args.baseline, map_location='cpu', weights_only=True)
    if (pose_checkpoint['schema'] != SCHEMA or pose_checkpoint['variant'] != VARIANT
            or pose_checkpoint['source_checkpoint_sha256'] != sha256(args.baseline)
            or pose_checkpoint['locked_manifest_sha256'] != locked_hash or baseline['locked_manifest_sha256'] != locked_hash):
        raise ValueError('Pose models do not match the locked dataset or each other')
    model = build_model(VARIANT).eval()
    model.load_state_dict(pose_checkpoint['state'], strict=True)
    encoder = FrozenVideoFeatures(args.encoder_weights, args.device, Path(args.run)/'features')
    provenance = dict(encoder_sha256=encoder.weights_sha256, baseline_sha256=sha256(args.baseline),
        pose_checkpoint_sha256=sha256(args.pose), locked_manifest_sha256=locked_hash,
        extraction_sha256=sha256(Path(__file__).with_name('rgb_onset_features.py')), decision_step_s=STEP_S)
    return model, pose_checkpoint, baseline, encoder, provenance


def fit(args, output):
    checkpoint_path = output/'rgb_readouts.pt'
    if checkpoint_path.exists():
        raise FileExistsError(checkpoint_path)
    started = time.monotonic()
    pose_model, pose_checkpoint, baseline, encoder, provenance = model_and_provenance(args)
    if sha256(args.train_index) != pose_checkpoint['protocol']['train_index_sha256']:
        raise ValueError('RGB training index must match the established pose experiment cohort')
    train = extract_contexts(args, pose_model, pose_checkpoint, encoder, 'train', args.train_index, output)
    development = [context for context in train if context['role'] == 'dev']
    pose_dev = modality_timeline(development, 'pose')
    current_scores = scores(pose_dev, 'current', None)
    reference = notification_summary(replay(pose_dev, current_scores, [baseline['thresholds'][0], 1.000001]))
    if not reference['one_to_three_second_check']['eligible_contexts'] or not any(c['onset'] is None for c in development):
        raise ValueError('Need both no-fight and complete fight-onset development contexts')
    thresholds = {'current': baseline['thresholds'][0]}
    development_reports, fitted, fit_counts = {'current': reference}, {}, {}
    for mode in ('pose', *RGB_MODES):
        dev_timeline = modality_timeline(development, mode)
        if mode == 'pose':
            prediction = scores(dev_timeline, mode, lambda x: pose_logits(pose_model, x))
            extra = [pose_checkpoint['thresholds'][0]]
        else:
            fitting = modality_timeline([context for context in train if context['role'] == 'fit'], mode)
            features, labels, weights, pairs = training_arrays(fitting)
            head = LinearReadout(features.shape[1]).eval()
            head.mean.copy_(features.mean(0))
            head.scale.copy_(features.std(0, correction=0).clamp_min(.01))
            fit_readout(head, features, labels, weights, pairs, penalty=.1, rank_weight=.5)
            fitted[mode] = head.state_dict()
            fit_counts[mode] = dict(positive=int(labels.sum()), negative=int((1-labels).sum()), same_source_pairs=len(pairs),
                eligible_sources=sum(any(r['valid_pose'] for r in c['records']) for c in fitting))
            prediction = scores(dev_timeline, mode, head)
            extra = []
        objective, summary = select(prediction, dev_timeline, reference, extra_thresholds=extra)
        thresholds[mode] = objective[-1]
        development_reports[mode] = summary
        print(f'{mode}: threshold={objective[-1]:.3f} timely={objective[0]} off_target={-objective[1]}', flush=True)
    report = dict(provenance, thresholds=thresholds, fit_counts=fit_counts, development=development_reports,
        dev_sources=len(development), seconds=round(time.monotonic()-started, 2), test_sources_used=0,
        policy='Matched scene-level confirmation. Maximize timely development warnings subject to the current model off-target and no-fight budgets.')
    with checkpoint_path.open('xb') as stream:
        torch.save(dict(schema=CHECKPOINT_SCHEMA, provenance=provenance, thresholds=thresholds, state=fitted), stream)
    write_json(output/'fit.json', report)


def compare(args, output):
    pose_model, pose_checkpoint, _, encoder, provenance = model_and_provenance(args)
    fitted_path = Path(args.run)/'fit/rgb_readouts.pt'
    frozen = torch.load(fitted_path, weights_only=True, map_location='cpu')
    if frozen['schema'] != CHECKPOINT_SCHEMA or frozen['provenance'] != provenance:
        raise ValueError('Evaluation must use the exact frozen training dependencies')
    contexts = extract_contexts(args, pose_model, pose_checkpoint, encoder, 'val', args.val_index, output)
    models = {'current': None, 'pose': lambda x: pose_logits(pose_model, x)}
    for mode in RGB_MODES:
        frozen_state = frozen['state'][mode]
        head = LinearReadout(len(frozen_state['mean'])).eval()
        head.load_state_dict(frozen_state, strict=True)
        models[mode] = head
    report, exported, model_scores = {}, [], {}
    for mode, model in models.items():
        timeline = modality_timeline(contexts, mode)
        model_scores[mode] = scores(timeline, mode, model)
        threshold = frozen['thresholds'][mode]
        replayed = replay(timeline, model_scores[mode], [threshold, 1.000001])
        report[mode] = dict(notifications=notification_summary(replayed), threshold=threshold,
            scored_decisions=sum(row['valid_pose'] for _, decisions in replayed for row in decisions))
        for (context, decisions), predictions in zip(replayed, model_scores[mode], strict=True):
            for row, prediction in zip(decisions, predictions, strict=True):
                exported.append(dict(mode=mode, video_id=context['video_id'], t_s=row['t_s'],
                    valid=row['valid_pose'], issued=row['alert_emitted'], status=row['candidate_status'],
                    score=prediction[0] if prediction is not None else None))
    paired_targets, paired_scores = [], {name: [] for name in models}
    for context, *mode_predictions in zip(contexts, *model_scores.values(), strict=True):
        for row, *predictions in zip(context['records'], *mode_predictions, strict=True):
            target = onset_target(row['t_s'], context['onset'], context['duration'], training=False)
            if target is not None and all(prediction is not None for prediction in predictions):
                paired_targets.append(target)
                for name, prediction in zip(models, predictions, strict=True):
                    paired_scores[name].append(prediction[0])
    for name in models:
        report[name]['matched_window_metrics'] = metrics(paired_targets, paired_scores[name], frozen['thresholds'][name])
        report[name]['matched_window_ranking'] = ranking(paired_targets, paired_scores[name]) if paired_targets else {}
    write_json(output/'comparison.json', dict(provenance, models=report, validation_sources=len(contexts),
        decisions=sum(len(c['records']) for c in contexts), fit_checkpoint_sha256=sha256(fitted_path),
        test_sources_used=0, scope='Short annotated UBI validation contexts and experimental scene-level notifications.'))
    write_csv(output/'scores.csv', exported)
    print(json.dumps({name: {'timely': result['notifications']['one_to_three_second_check'],
        'off_target': result['notifications']['off_target_notifications'], 'scored': result['scored_decisions']}
        for name, result in report.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit', 'compare'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--label', default='historical')
    parser.add_argument('--locked', default='data/foundation/v1/ubi_locked.csv')
    parser.add_argument('--train-index', default='outputs/data_quality_v1/train_index.json')
    parser.add_argument('--val-index', default='data/pose_cache/advanced_v1/val_index.json')
    parser.add_argument('--baseline', default='weights/baseline_weak_onset_guarded_v1.pt')
    parser.add_argument('--pose', default='outputs/early_onset_ubi_v1/fit/candidate.pt')
    parser.add_argument('--encoder-weights', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if not args.label.isidentifier():
        parser.error('Use a single directory label for the validation cohort')
    torch.set_num_threads(4)
    output = Path(args.run)/('fit' if args.command == 'fit' else args.label)
    (fit if args.command == 'fit' else compare)(args, output)


if __name__ == '__main__':
    main()
