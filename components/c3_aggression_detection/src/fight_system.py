"""Recorded-video UBI fight research system with independently scored tasks."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from src.advanced_data import weak_targets
from src.advanced_experiment import metrics
from src.diagnose_stgcn import ranking
from src.early_onset_experiment import collect, fit_readout, notification_summary
from src.fight_system_data import collect_dataset, load_base
from src.fight_system_policy import active_summary, fuse_scores, issue, select_policy, within_source_onset_ranking
from src.foundation_io import sha256, video_id, write_csv, write_json
from src.lock_splits import load_locked
from src.pose_sequences import extract_video, load_cache
from src.predict_advanced import render
from src.rgb_onset_features import FrozenVideoFeatures
from src.rgb_onset_pilot import LinearReadout, STEP_S, modality_timeline, scores


SCHEMA = 'c3_dual_fight_ubi_v1'


def load_head(state):
    head = LinearReadout(len(state['mean'])).eval()
    head.load_state_dict(state, strict=True)
    return head


def early_branches(contexts, dependencies):
    pose_model, _, baseline, _, rgb, _ = dependencies
    pose_timeline = modality_timeline(contexts, 'pose')
    fusion_timeline = modality_timeline(contexts, 'rgb_pose')
    current = [[value[0] if value is not None else None for value in clip]
        for clip in scores(pose_timeline, 'current', None)]
    pose = [[value[0] if value is not None else None for value in clip]
        for clip in scores(pose_timeline, 'pose', pose_model.onset_logit)]
    multimodal = [[value[0] if value is not None else None for value in clip]
        for clip in scores(fusion_timeline, 'rgb_pose', load_head(rgb['state']['rgb_pose']))]
    branches = [current, pose, multimodal]
    references = (baseline['thresholds'][0], rgb['thresholds']['pose'], rgb['thresholds']['rgb_pose'])
    return dict(current=current, pose=pose, rgb_pose=multimodal,
        fused_max=fuse_scores(branches, references, max), fused_mean=fuse_scores(branches, references, mean))


def baseline_active(contexts):
    return [[float(row['baseline'][1]) if row['valid_pose'] else None for row in context['records']]
        for context in contexts]


def active_features(contexts):
    timeline = modality_timeline(contexts, 'rgb_pose')
    features, labels, groups = [], [], []
    for context in timeline:
        for record in context['records']:
            if record['valid_pose']:
                target, mask = weak_targets(record['t_s'], context['intervals'])
                if mask[1]:
                    features.append(record['features'])
                    labels.append(int(target[1]))
                    groups.append(context['group'])
    if set(labels) != {0, 1}:
        raise ValueError('Active-fight fitting requires published positive and negative segments')
    strata = Counter(zip(groups, labels))
    class_groups = Counter(target for _, target in strata)
    weights = [1./(2*class_groups[target]*strata[group, target]) for group, target in zip(groups, labels)]
    return torch.from_numpy(np.stack(features)), torch.tensor(labels, dtype=torch.float32), torch.tensor(weights), class_groups


def active_branch(contexts, head):
    return [[value[0] if value is not None else None for value in clip]
        for clip in scores(modality_timeline(contexts, 'rgb_pose'), 'rgb_pose', head)]


def fit(args, dependencies):
    start = time.monotonic()
    baseline = dependencies[2]
    output = Path(args.out)
    checkpoint = output/'system.pt'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    contexts = collect_dataset(args, dependencies, args.train_index, 'train')
    development = [context for context in contexts if context['role'] == 'dev']
    fitting = [context for context in contexts if context['role'] == 'fit']
    early = early_branches(development, dependencies)
    reference_early = notification_summary(issue(development, early['current'], baseline['thresholds'][0]))
    candidates = {name: select_policy(development, predictions, reference_early, notification_summary, None)
        for name, predictions in early.items()}
    early_choice = max(candidates, key=lambda name: candidates[name][0][:3])
    selected_early, early_report = candidates[early_choice]
    features, labels, weights, groups = active_features(fitting)
    active_head = LinearReadout(features.shape[1]).eval()
    active_head.mean.copy_(features.mean(0))
    active_head.scale.copy_(features.std(0, correction=0).clamp_min(.01))
    fit_readout(active_head, features, labels, weights, [], penalty=.1, rank_weight=0.)
    active_ref = active_summary(issue(development, baseline_active(development), baseline['thresholds'][1], active=True))
    selected_active, active_report = select_policy(development, active_branch(development, active_head), active_ref,
        active_summary, 'detected_events', active=True)
    output.mkdir(parents=True, exist_ok=True)
    bundle = dict(schema=SCHEMA, provenance=dependencies[-1], early_branch=early_choice,
        research_thresholds=[selected_early[-1], selected_active[-1]], active_state=active_head.state_dict(),
        operational_alerts_enabled=False, verified_early_aggression=False, test_sources_used=0)
    with checkpoint.open('xb') as stream:
        torch.save(bundle, stream)
    report = dict(early_branch=early_choice, research_thresholds=bundle['research_thresholds'],
        development_early=early_report, development_active=active_report, development_current_early=reference_early,
        development_current_active=active_ref, fit_positive_windows=int(labels.sum()),
        fit_negative_windows=int((1-labels).sum()), active_source_groups_by_label={str(k): v for k,v in groups.items()},
        early_trials={name: {'selection': result[0], 'summary': result[1]['one_to_three_second_check']}
            for name, result in candidates.items()},
        checkpoint_sha256=sha256(checkpoint), elapsed_s=round(time.monotonic()-start, 2), test_sources_used=0)
    write_json(output/'fit.json', report)
    print(f"Fit from existing annotations. Early policy: {early_choice}, active threshold: {selected_active[-1]:.3f}", flush=True)


def load_system(args, dependencies):
    checkpoint = Path(args.out)/'system.pt'
    config = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if (config['schema'] != SCHEMA or config['provenance'] != dependencies[-1]
            or config['operational_alerts_enabled'] is not False):
        raise ValueError('Expected a frozen research system with matching model and encoder dependencies')
    return config, checkpoint


def compare(args, dependencies):
    config, checkpoint = load_system(args, dependencies)
    baseline, pilot = dependencies[2], dependencies[4]
    contexts = collect_dataset(args, dependencies, args.val_index, 'val')
    early = early_branches(contexts, dependencies)
    early_threshold, active_threshold = config['research_thresholds']
    incoming = {
        'current': (early['current'], baseline['thresholds'][0]),
        'previous_rgb_pose': (early['rgb_pose'], pilot['thresholds']['rgb_pose']),
        'candidate': (early[config['early_branch']], early_threshold),
    }
    events = {name: notification_summary(issue(contexts, predictions, threshold))
        for name, (predictions, threshold) in incoming.items()}
    within_source = {name: within_source_onset_ranking(contexts, predictions)
        for name, (predictions, _) in incoming.items()}
    active_inputs = {
        'pose_reference': (baseline_active(contexts), baseline['thresholds'][1]),
        'trained_rgb_pose': (active_branch(contexts, load_head(config['active_state'])), active_threshold),
    }
    labels, paired_scores = [], {name: [] for name in active_inputs}
    for clip in zip(contexts, *(values[0] for values in active_inputs.values()), strict=True):
        context, *predictions = clip
        for row, *probabilities in zip(context['records'], *predictions, strict=True):
            target, mask = weak_targets(row['t_s'], context['intervals'])
            if mask[1] and all(probability is not None for probability in probabilities):
                labels.append(int(target[1]))
                for name, probability in zip(active_inputs, probabilities, strict=True):
                    paired_scores[name].append(probability)
    activity = {}
    for name, (probabilities, threshold) in active_inputs.items():
        active = active_summary(issue(contexts, probabilities, threshold, active=True))
        y, p = [], []
        for context, clip in zip(contexts, probabilities, strict=True):
            for row, probability in zip(context['records'], clip, strict=True):
                target, mask = weak_targets(row['t_s'], context['intervals'])
                if probability is not None and mask[1]:
                    y.append(int(target[1]))
                    p.append(probability)
        active.update(window_metrics=metrics(y, p, threshold), ranking=ranking(y, p) if y else {},
            paired_window_metrics=metrics(labels, paired_scores[name], threshold))
        activity[name] = active
    output = Path(args.out)/args.label
    write_json(output/'comparison.json', dict(early=events, within_source_onset=within_source, active=activity,
        decisions=sum(len(c['records']) for c in contexts),
        sources=len(contexts), pose_index_sha256=sha256(args.val_index), system_sha256=sha256(checkpoint),
        test_sources_used=0, scope='Publisher-annotated fight intervals in short validation contexts.'))
    for name, report in events.items():
        print(f"early {name}: {report['one_to_three_second_check']} off-target={report['off_target_notifications']}", flush=True)
    for name, report in activity.items():
        print(f"active {name}: {report['detected_events']}/{report['eligible_events']} off-target={report['off_target_notifications']}", flush=True)


def predict(args, dependencies):
    config, checkpoint = load_system(args, dependencies)
    pose_model, pose, _, _, pilot, _ = dependencies
    source = Path(args.video).resolve(strict=True)
    key, digest = video_id(source), sha256(source)
    if any(row['split'] == 'test' and (row['video_id'] == key or row['content_sha256'] == digest)
           for row in load_locked(args.locked)):
        raise ValueError('Locked test recordings are reserved for final research evaluation')
    output = (Path(args.out)/args.label).resolve()
    if not output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Prediction output must be inside Component 03')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source_row = dict(video_id=key, video=str(source), content_sha256=digest, intervals='[]', leakage_group=key)
    cache, metadata = extract_video(source_row, output/'pose', start=args.start, end=args.start+args.seconds)
    source_row['duration_s'] = metadata['source_duration_s']
    entry = dict(path=str(cache), cache_sha256=sha256(cache), source_sha256=digest)
    encoder = FrozenVideoFeatures(args.encoder_weights, args.device, output/'rgb')
    contexts = collect(pose_model, {key: source_row}, {key: entry}, {key: 'inference'}, pose['feature_contract'],
        step_s=STEP_S, attach_features=encoder, inference_only=True)
    early_branch = 'rgb_pose' if args.early_policy == 'previous_rgb_pose' else config['early_branch']
    early = early_branches(contexts, dependencies)[early_branch]
    active = active_branch(contexts, load_head(config['active_state']))
    early_threshold, active_threshold = config['research_thresholds']
    if args.early_policy == 'previous_rgb_pose':
        early_threshold = pilot['thresholds']['rgb_pose']
    early_rows = issue(contexts, early, early_threshold)[0][1]
    active_rows = issue(contexts, active, active_threshold, active=True)[0][1]
    decisions = []
    for early_row, active_row in zip(early_rows, active_rows, strict=True):
        kinds = [label for row, label in ((early_row, 'EARLY_WARNING'), (active_row, 'ACTIVE_FIGHT')) if row['alert_emitted']]
        status = ' + '.join(kinds) if kinds else ('INSUFFICIENT EVIDENCE' if early_row['score'] is None
            and active_row['score'] is None else 'RESEARCH SCORES')
        decisions.append(dict(t_s=early_row['t_s'], status=status, smoothed_onset_score=early_row['smoothed'],
            smoothed_fight_score=active_row['smoothed'], early_score=early_row['score'], active_score=active_row['score'],
            early_warning=early_row['alert_emitted'], active_fight=active_row['alert_emitted']))
    write_csv(output/'scores.csv', decisions)
    write_json(output/'notifications.json', dict(research_only=True, early_policy=args.early_policy,
        notifications=[row for row in decisions if row['early_warning'] or row['active_fight']]))
    if not args.no_render:
        arrays, _ = load_cache(cache)
        render(decisions, metadata, output, arrays, onset_label='UBI onset 1-3s')
    result = dict(early_warnings=sum(row['early_warning'] for row in decisions),
        active_fight_notifications=sum(row['active_fight'] for row in decisions), decisions=len(decisions),
        source_sha256=digest, system_sha256=sha256(checkpoint), runtime_seconds=round(time.monotonic()-started, 2),
        early_policy=args.early_policy, early_branch=early_branch, thresholds=[early_threshold, active_threshold],
        source_bounds_s=[metadata['extracted_start_s'], metadata['extracted_end_s']],
        operational_alerts_enabled=False, verified_early_aggression=False)
    write_json(output/'prediction.json', result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit', 'compare', 'predict'))
    parser.add_argument('--out', default='outputs/fight_system_v1')
    parser.add_argument('--run', default='outputs/rgb_onset_pilot_v1')
    parser.add_argument('--locked', default='data/foundation/v1/ubi_locked.csv')
    parser.add_argument('--train-index', default='outputs/data_quality_v1/train_index.json')
    parser.add_argument('--val-index', default='data/pose_cache/advanced_v1/val_index.json')
    parser.add_argument('--pose', default='outputs/early_onset_ubi_v1/fit/candidate.pt')
    parser.add_argument('--baseline', default='weights/baseline_weak_onset_guarded_v1.pt')
    parser.add_argument('--encoder-weights', default='outputs/rgb_onset_pilot_v1/encoder/checkpoints/mc3_18-a90a0ba3.pth')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--early-policy', choices=('frozen', 'previous_rgb_pose'), default='frozen')
    parser.add_argument('--label', default='historical')
    parser.add_argument('--video')
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    if not args.label.isidentifier():
        parser.error('Use a single directory label')
    if args.command == 'predict' and (not args.video or not math.isfinite(args.start) or not math.isfinite(args.seconds)
            or args.start < 0 or args.seconds <= 0):
        parser.error('Prediction requires a video and a finite positive interval')
    torch.set_num_threads(4)
    {'fit': fit, 'compare': compare, 'predict': predict}[args.command](args, load_base(args))


if __name__ == '__main__':
    main()
