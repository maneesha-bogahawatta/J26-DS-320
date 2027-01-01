"""Fit and compare an opt-in early warning model with UBI publisher labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.advanced_experiment import SCHEMA, build_model, metrics
from src.diagnose_stgcn import ranking
from src.early_onset_cohort import first_onset, label_conflict, load_index
from src.evaluate_warning_contexts import TIMESTAMP_TOLERANCE_S, onset_context, summarize_contexts
from src.foundation_io import sha256, write_csv, write_json
from src.lock_splits import load_locked
from src.pose_dataset import sequence_window
from src.pose_sequences import load_cache
from src.predict_advanced import CausalDecision, pose_evidence, score_cache


VARIANT = 'early_onset_ubi'
STEP_S = .2


def onset_target(time_s, onset, duration, *, training):
    if onset is None:
        return 0 if time_s+3. <= duration+TIMESTAMP_TOLERANCE_S else None
    lead = onset-time_s
    if lead <= 0:
        return None
    if training and (lead < 1.1 or abs(lead-3.) < .1):
        return None
    return int(1.-TIMESTAMP_TOLERANCE_S <= lead <= 3.+TIMESTAMP_TOLERANCE_S)


def verified_cache(row, entry, contract):
    if sha256(entry['path']) != entry['cache_sha256']:
        raise ValueError(f"Indexed cache changed: {row['video_id']}")
    arrays, meta = load_cache(entry['path'])
    if (meta['video_id'] != row['video_id'] or meta['source_sha256'] != row['content_sha256']
            or {key: meta.get(key) for key in contract} != contract):
        raise ValueError(f"Incompatible cache: {row['video_id']}")
    return arrays, meta


def role_assignment(rows, entries, original, expanded):
    group_roles = {}
    roles = {}
    for key in entries:
        if key not in original and key not in expanded:
            raise ValueError(f'Missing fitting role for {key}')
        role = original.get(key, expanded.get(key))
        if role not in ('fit', 'dev') or (key in expanded and expanded[key] != role):
            raise ValueError(f'Conflicting fitting role for {key}')
        group = rows[key]['leakage_group']
        if group_roles.setdefault(group, role) != role:
            raise ValueError(f'Duplicate-source group crosses fitting and development: {group}')
        roles[key] = role
    return roles


@torch.inference_mode()
def feature_batch(model, samples):
    sk, temporal, joint, times = (torch.from_numpy(np.stack([sample[key] for sample in samples]))
        for key in ('sk', 'temporal_mask', 'joint_mask', 'frame_times'))
    logits = model.baseline(sk, temporal, joint)['logits']
    return model.features(sk, temporal, joint, times, logits).numpy(), logits.sigmoid().numpy()


def collect(model, rows, entries, roles, contract, *, step_s=STEP_S, attach_features=None, inference_only=False):
    contexts = []
    for count, (key, entry) in enumerate(sorted(entries.items()), 1):
        row = rows[key]
        if not inference_only and label_conflict(row):
            print(f'Skipping conflicting training label: {key}', flush=True)
            continue
        arrays, meta = verified_cache(row, entry, contract)
        start, end = (meta['extracted_start_s'], meta['extracted_end_s'])
        onset = first_onset(row)
        if not inference_only and end-start > 14.:
            anchor = onset-10. if onset is not None else (start+end-14.)/2.
            start = max(start, min(anchor, end-14.))
            end = start+14.
        last = -np.inf
        records, samples, usable = [], [], []
        for index, t in enumerate(arrays['t']):
            if not start <= t < end or t-last < step_s-1e-8:
                continue
            last = t
            sample = sequence_window(arrays, index)
            valid = bool(sample['temporal_mask'].sum() >= 8 and sample['quality'] >= .45
                and sample['observed_mask'][-1].sum(0).max() >= 6)
            record = dict(t_s=float(t), valid_pose=valid, segment_id=int(arrays['segment_id'][index]),
                source_frame_number=int(arrays['frame_index'][index]))
            if valid:
                record['ids'] = json.loads(pose_evidence(arrays, sample, index)['track_ids_json'])
                samples.append(sample)
                usable.append(record)
            records.append(record)
        for offset in range(0, len(samples), 32):
            features, baseline = feature_batch(model, samples[offset:offset+32])
            for record, vector, scores in zip(usable[offset:offset+32], features, baseline):
                record.update(features=vector, baseline=scores)
        if attach_features is not None:
            attach_features(row, entry, arrays, meta, records)
        contexts.append(dict(video_id=key, group=row['leakage_group'], role=roles[key],
            onset=onset, duration=float(row['duration_s']), start=start, end=end, records=records))
        if count % 20 == 0 or count == len(entries):
            print(f'Processed {count}/{len(entries)} training/development caches', flush=True)
    return contexts


def training_arrays(fit):
    features, targets, groups, pair_indices = [], [], [], []
    for context in fit:
        earlier, near = [], []
        for record in context['records']:
            if not record['valid_pose']:
                continue
            target = onset_target(record['t_s'], context['onset'], context['duration'], training=True)
            if target is None:
                continue
            (near if target else earlier).append(len(features))
            features.append(record['features'])
            targets.append(target)
            groups.append(context['group'])
        if context['onset'] is not None and near and earlier:
            pair_indices.append((near, earlier))
    if set(targets) != {0, 1}:
        raise ValueError('Fit requires positive and negative publisher-onset examples')
    strata = Counter(zip(groups, targets))
    class_groups = Counter(target for _, target in strata)
    weights = [1./(2*class_groups[target]*strata[group, target]) for group, target in zip(groups, targets)]
    return torch.tensor(np.stack(features)), torch.tensor(targets, dtype=torch.float32), torch.tensor(weights), pair_indices


def fit_readout(model, features, labels, weights, pair_indices, penalty, rank_weight,
                pairwise_ranking=False, rank_margin=0.):
    with torch.no_grad():
        model.readout.weight.zero_()
        model.readout.bias.zero_()
    normalized = model.normalized_features(features)
    rank_weights = None
    if pairwise_ranking and pair_indices:
        deltas = [(normalized[near, None]-normalized[earlier][None]).reshape(-1, normalized.shape[1])
            for near, earlier in pair_indices]
        rank_weights = torch.cat([torch.full((len(delta),), 1./(len(deltas)*len(delta))) for delta in deltas])
        deltas = torch.cat(deltas)
    else:
        deltas = [normalized[near].mean(0)-normalized[earlier].mean(0) for near, earlier in pair_indices]
        deltas = torch.stack(deltas) if deltas else None
    optimizer = torch.optim.LBFGS(model.readout.parameters(), max_iter=65, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        logits = model.readout(normalized).squeeze(1)
        loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction='none')*weights).sum()
        loss = loss + penalty*model.readout.weight.square().sum()/2.
        if rank_weight and deltas is not None:
            ranked = F.softplus(rank_margin-(deltas@model.readout.weight.T)).squeeze(1)
            loss = loss + rank_weight*((ranked*rank_weights).sum() if rank_weights is not None else ranked.mean())
        loss.backward()
        return loss

    optimizer.step(closure)


def replay(contexts, predictions, thresholds):
    results = []
    for context, scores in zip(contexts, predictions, strict=True):
        policy = CausalDecision(thresholds)
        decisions = []
        for record, probability in zip(context['records'], scores, strict=True):
            status, _, alert = policy.update(record['t_s'], probability, record['valid_pose'],
                record['segment_id'], identity=record.get('ids', []))
            decisions.append(dict(record, candidate_status=status, alert_emitted=alert))
        results.append((context, decisions))
    return results


def notification_summary(timelines):
    event_rows = []
    control_notifications = outside_known_context = 0
    for context, decisions in timelines:
        onset = context['onset']
        if onset is None:
            control_notifications += sum(row['alert_emitted'] for row in decisions)
            continue
        event = onset_context(onset, decisions, context['start'], context['end'])
        if event is None:
            outside_known_context += sum(row['alert_emitted'] for row in decisions)
        else:
            event_rows.append(dict(event, video_id=context['video_id']))
    summary = summarize_contexts(event_rows)
    counts = summary['notification_timing_counts']
    return dict(summary, no_fight_notifications=control_notifications, events=event_rows,
        notifications_outside_onset_context=outside_known_context,
        off_target_notifications=control_notifications+outside_known_context+counts['more_than_three_s_before']
            +counts['under_one_s_before']+counts['at_or_after_onset'])


def probabilities(model, contexts):
    result = []
    with torch.no_grad():
        for context in contexts:
            visible = [record for record in context['records'] if record['valid_pose']]
            scores = iter(model.onset_logit(torch.tensor(np.stack([r['features'] for r in visible]))).sigmoid().tolist()) if visible else iter(())
            result.append([(next(scores), record['baseline'][1]) if record['valid_pose'] else None
                for record in context['records']])
    return result


def select(scores, contexts, reference, extra_thresholds=()):
    best = None
    for threshold in [*np.linspace(.05, .95, 91).tolist(), *extra_thresholds, 1.000001]:
        summary = notification_summary(replay(contexts, scores, [threshold, 1.000001]))
        if (summary['off_target_notifications'] > reference['off_target_notifications']
                or summary['no_fight_notifications'] > reference['no_fight_notifications']):
            continue
        early = summary['one_to_three_second_check']['warned_contexts']
        objective = (early, -summary['off_target_notifications'], -summary['no_fight_notifications'], threshold)
        if best is None or objective > best[0]:
            best = objective, summary
    return best


def fit(args):
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == 'train'}
    locked_hash = sha256(args.locked)
    entries = load_index(args.train_index, locked_hash, rows, 'train')
    baseline = torch.load(args.baseline, map_location='cpu', weights_only=True)
    original, expanded = (json.loads(Path(path).read_text(encoding='utf-8')) for path in (args.roles, args.expanded_roles))
    if (baseline['schema'] != SCHEMA or baseline['variant'] != 'baseline' or baseline['operational_alerts_enabled']
            or baseline['locked_manifest_sha256'] != locked_hash or original['windows_sha256'] != baseline['windows_sha256']
            or any(meta['locked_manifest_sha256'] != locked_hash for meta in (original, expanded))):
        raise ValueError('Training roles must match the baseline and locked manifest')
    roles = role_assignment(rows, entries, original['roles'], expanded['roles'])
    output = Path(args.out_dir)
    candidate_path = output/'candidate.pt'
    control_path = output/'threshold_control.pt'
    for path in (candidate_path, control_path):
        if path.exists():
            raise FileExistsError(path)
    torch.manual_seed(73)
    model = build_model(VARIANT).eval()
    model.baseline.load_state_dict(baseline['state'], strict=True)
    contexts = collect(model, rows, entries, roles, baseline['feature_contract'])
    fitting = [context for context in contexts if context['role'] == 'fit']
    development = [context for context in contexts if context['role'] == 'dev']
    features, labels, weights, pairs = training_arrays(fitting)
    model.feature_mean.copy_(features.mean(0))
    model.feature_scale.copy_(features.std(0, correction=0).clamp_min(.01))
    ref_scores = [[row.get('baseline') for row in context['records']] for context in development]
    reference = notification_summary(replay(development, ref_scores, [baseline['thresholds'][0], 1.000001]))
    if not reference['one_to_three_second_check']['eligible_contexts'] or not any(c['onset'] is None for c in development):
        raise ValueError('Development needs both complete pre-onset and no-fight contexts')
    control_objective, control_summary = select(ref_scores, development, reference, [baseline['thresholds'][0]])
    best = None
    trials = []
    for penalty in (.02, .1, .5):
        for rank_weight in (0., .5):
            fit_readout(model, features, labels, weights, pairs, penalty, rank_weight)
            dev_scores = probabilities(model, development)
            objective, summary = select(dev_scores, development, reference)
            targets, values = [], []
            for context, scores in zip(development, dev_scores, strict=True):
                for record, probability in zip(context['records'], scores, strict=True):
                    target = onset_target(record['t_s'], context['onset'], context['duration'], training=False)
                    if probability is not None and target is not None:
                        targets.append(target)
                        values.append(probability[0])
            ap = metrics(targets, values)['average_precision']
            summary.pop('events')
            item = dict(penalty=penalty, ranking_weight=rank_weight, threshold=objective[-1],
                        development_ap=ap, development_notifications=summary)
            trials.append(item)
            print(json.dumps({**{k: item[k] for k in ('penalty','ranking_weight','threshold','development_ap')},
                'timely': objective[0], 'off_target': -objective[1]}), flush=True)
            key = (*objective[:3], ap if ap is not None else -1.)
            if best is None or key > best[0]:
                best = key, {name: value.clone() for name, value in model.state_dict().items()}, item
    _, state, selected = best
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(locked_manifest_sha256=locked_hash, train_index_sha256=sha256(args.train_index),
        baseline_sha256=sha256(args.baseline), original_roles_sha256=sha256(args.roles),
        expanded_roles_sha256=sha256(args.expanded_roles), selected=selected,
        target='Publisher first fight onset 1–3 s ahead. Fit masks late and boundary-adjacent windows.',
        threshold_policy='Maximize timely development events without increasing baseline off-target or no-fight notifications. Then prefer fewer off-target notifications.',
        fit_sources=len(fitting), dev_sources=len(development), fit_positive_windows=int(labels.sum()),
        fit_negative_windows=int((1-labels).sum()), fit_same_recording_pairs=len(pairs),
        roles=roles, baseline_development=reference, trials=trials, test_sources_used=0,
        threshold_control_development=dict(threshold=control_objective[-1], notifications=control_summary))
    checkpoint = dict(schema=SCHEMA, variant=VARIANT, state=state, feature_contract=baseline['feature_contract'],
        thresholds=[selected['threshold'], baseline['thresholds'][1]], locked_manifest_sha256=locked_hash,
        source_checkpoint_sha256=protocol['baseline_sha256'], protocol=protocol,
        trained_heads=['weak_first_onset_between_1_and_3s', 'retained_baseline_active_fight'],
        research_alert_heads_enabled=[True, False], verified_early_aggression_claim=False,
        supervision='weak_ubi_first_onset_1_to_3_seconds', operational_alerts_enabled=False, calibration='UNVALIDATED')
    with candidate_path.open('xb') as stream:
        torch.save(checkpoint, stream)
    control = dict(baseline, thresholds=[control_objective[-1], baseline['thresholds'][1]],
        threshold_control_source_sha256=protocol['baseline_sha256'], threshold_control_selected_on='train development')
    with control_path.open('xb') as stream:
        torch.save(control, stream)
    write_json(output/'training.json', dict(protocol, candidate_sha256=sha256(candidate_path),
        threshold_control_sha256=sha256(control_path)))


def compare(args):
    locked_hash = sha256(args.locked)
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == 'val'}
    entries = load_index(args.val_index, locked_hash, rows, 'val')
    candidate = torch.load(args.candidate, map_location='cpu', weights_only=True)
    baseline = torch.load(args.baseline, map_location='cpu', weights_only=True)
    if (candidate['locked_manifest_sha256'] != locked_hash or candidate['variant'] != VARIANT
            or candidate['source_checkpoint_sha256'] != sha256(args.baseline)
            or baseline['locked_manifest_sha256'] != locked_hash):
        raise ValueError('Candidate, baseline and locked manifest do not match')
    models = {'current': (args.baseline, baseline), 'candidate': (args.candidate, candidate)}
    if args.threshold_control:
        control = torch.load(args.threshold_control, map_location='cpu', weights_only=True)
        if (control['threshold_control_source_sha256'] != sha256(args.baseline)
                or any(control[key] != baseline[key] for key in ('variant', 'feature_contract',
                    'locked_manifest_sha256', 'research_alert_heads_enabled', 'operational_alerts_enabled'))
                or control['thresholds'][1] != baseline['thresholds'][1]
                or control['state'].keys() != baseline['state'].keys()
                or any(not torch.equal(control['state'][key], tensor) for key, tensor in baseline['state'].items())):
            raise ValueError('Threshold control must use the exact current model weights')
        models['threshold_control'] = (args.threshold_control, control)
    all_scores = []
    timelines = {name: [] for name in models}
    differences = []
    for key, entry in sorted(entries.items()):
        row = rows[key]
        if label_conflict(row) or sha256(entry['path']) != entry['cache_sha256']:
            raise ValueError(f'Conflicting label or changed cache for {key}')
        observed = {}
        for name, (path, _) in models.items():
            records, _, meta, _, _ = score_cache(path, entry['path'], research_alerts=True,
                expected_source=dict(video_id=key, source_sha256=row['content_sha256']))
            context = dict(video_id=key, onset=first_onset(row), start=meta['extracted_start_s'], end=meta['extracted_end_s'])
            timelines[name].append((context, records))
            observed[name] = records
        for decisions in zip(*observed.values(), strict=True):
            current = decisions[0]
            target = onset_target(current['t_s'], context['onset'], float(row['duration_s']), training=False)
            scored = dict(video_id=key, t_s=current['t_s'], valid_pose=current['valid_pose'], target=target)
            for name, record in zip(observed, decisions, strict=True):
                if any(current[field] != record[field] for field in ('t_s', 'valid_pose', 'track_ids_json', 'segment_id')):
                    raise ValueError('Model decision timelines differ')
                if current['valid_pose']:
                    differences.append(abs(current['fight_score']-record['fight_score']))
                scored[name+'_score'] = record['weak_onset_score']
                scored[name+'_notification'] = record['alert_emitted']
            all_scores.append(scored)
        print(f'Compared validation context {key}', flush=True)
    if max(differences, default=0.) != 0.:
        raise ValueError('Candidate changed active-fight scores')
    usable = [r for r in all_scores if r['valid_pose'] and r['target'] is not None]
    summary = {}
    for name, (_, checkpoint) in models.items():
        y = [r['target'] for r in usable]
        p = [r[name+'_score'] for r in usable]
        summary[name] = dict(notifications=notification_summary(timelines[name]),
            window_metrics=metrics(y, p, checkpoint['thresholds'][0]), ranking=ranking(y, p) if y else {})
    before, after = (summary[name]['notifications'] for name in ('current', 'candidate'))
    observed_gain = (after['one_to_three_second_check']['warned_contexts'] > before['one_to_three_second_check']['warned_contexts']
        and after['off_target_notifications'] <= before['off_target_notifications']
        and after['no_fight_notifications'] <= before['no_fight_notifications'])
    report = dict(summary, validation_sources=len(entries), validation_index_sha256=sha256(args.val_index),
        usable_decisions=sum(r['valid_pose'] for r in all_scores), total_decisions=len(all_scores),
        baseline_sha256=sha256(args.baseline), candidate_sha256=sha256(args.candidate),
        threshold_control_sha256=sha256(args.threshold_control) if args.threshold_control else None,
        max_active_score_difference=max(differences, default=None), test_sources_used=0,
        constrained_timely_warning_gain_observed=observed_gain, operational_alerts_enabled=False,
        label_scope='Publisher first fight onset. Annotations do not establish first harmful contact.',
        exposure='Selected short contexts. Off-target notification counts are descriptive and not a population false-warning rate.')
    output = Path(args.out_dir)
    write_json(output/'comparison.json', report)
    write_csv(output/'paired_scores.csv', all_scores)
    print(json.dumps({name: report[name]['notifications']['one_to_three_second_check'] for name in summary}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit', 'compare'))
    parser.add_argument('--locked', default='data/foundation/v1/ubi_locked.csv')
    parser.add_argument('--baseline', default='weights/baseline_weak_onset_guarded_v1.pt')
    parser.add_argument('--train-index', default='outputs/data_quality_v1/train_index.json')
    parser.add_argument('--roles', default='data/pose_cache/advanced_v1/windows/metadata.json')
    parser.add_argument('--expanded-roles', default='data/pose_cache/model_improvement_expanded_v1/windows/metadata.json')
    parser.add_argument('--val-index', default='data/pose_cache/advanced_v1/val_index.json')
    parser.add_argument('--candidate')
    parser.add_argument('--threshold-control')
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    if args.command == 'compare' and not args.candidate:
        parser.error('Comparison requires a frozen candidate checkpoint')
    torch.set_num_threads(2)
    (fit if args.command == 'fit' else compare)(args)


if __name__ == '__main__':
    main()
