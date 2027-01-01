"""Continuous warning episodes, source-paired uncertainty and calibration diagnostics."""
from collections import defaultdict, deque
import math
import time

import numpy as np
import torch

from src.advanced_experiment import metrics
from .data import source_samples, covered


def binary_metrics(labels, scores, threshold=.5):
    result = metrics(np.asarray(labels, int), np.asarray(scores, float), threshold)
    if not len(labels):
        return result
    tn, fp, fn = result['tn'], result['fp'], result['fn']
    negative_f1 = 2*tn/max(1, 2*tn+fp+fn)
    result['macro_f1'] = (result['f1']+negative_f1)/2
    y = np.asarray(labels); p = np.asarray(scores)
    result['brier'] = float(np.mean((y-p)**2))
    bins = []
    for i in range(10):
        chosen = (p >= i/10) & ((p < (i+1)/10) if i < 9 else (p <= 1))
        if chosen.any():
            bins.append(dict(n=int(chosen.sum()), mean_score=float(p[chosen].mean()), observed_rate=float(y[chosen].mean())))
    result['reliability_bins'] = bins
    result['ece'] = sum(v['n']*abs(v['mean_score']-v['observed_rate']) for v in bins)/len(y)
    return result


def model_batch(samples):
    fields = ('sk', 'observed_mask', 'temporal_mask', 'frame_times', 'speech', 'speech_available')
    return {k: torch.as_tensor(np.asarray([s[k] for s in samples])) for k in fields}


def predict_sources(model, rows, frames, temperature=1., batch_size=16, trained_heads=None):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be positive')
    trained_heads = trained_heads or {'forecast': True, 'physical': True, 'verbal': True}
    model.eval(); records = []
    def flush(pending, row):
        started = time.perf_counter()
        with torch.no_grad():
            output = model(**model_batch(pending))
            probabilities = (output['forecast_logits']/temperature).softmax(-1)[:, 1:].cumsum(-1).numpy()
            physical = output['physical_logit'].sigmoid().numpy()
            verbal = output['verbal_logit'].sigmoid().numpy()
        elapsed = time.perf_counter()-started
        for i, sample in enumerate(pending):
            valid = bool(output['valid_pose'][i]) and sample['valid_pose']
            voice = bool(output['verbal_available'][i]) and trained_heads.get('verbal', False)
            risk = probabilities[i].tolist() if valid and trained_heads.get('forecast') else None
            records.append(dict(source_id=row['source_id'], source_group=row['source_group'],
                t_s=sample['cutoff_s'], valid_pose=valid, risk_scores=risk,
                physical_score=float(physical[i]) if valid and trained_heads.get('physical') else None,
                verbal_score=float(verbal[i]) if voice else None,
                speech_available=sample['speech_available'], speech_end_s=sample['speech_end_s'], language=sample['language'],
                verbal_key=sample['verbal_key'],
                response_available=bool(output['response_available'][i]), quality=float(sample['quality']),
                track_ids=sample['selected_ids'].tolist(), segment_id=sample['segment_id'],
                targets=sample['targets'].tolist(), target_mask=sample['target_mask'].tolist(),
                model_seconds=elapsed/len(pending), operational_notification=False,
                status='RESEARCH_SCORES' if risk is not None else 'ABSTAIN_POSE_OR_UNTRAINED_HEAD'))
    for row in rows:
        pending = []
        for sample in source_samples(row, frames):
            pending.append(sample)
            if len(pending) == batch_size:
                flush(pending, row); pending = []
        if pending:
            flush(pending, row)
    return records


def warning_episodes(records, threshold):
    history = deque(maxlen=3); active = False; previous = None; last_warning = -math.inf
    warnings = []
    for r in sorted(records, key=lambda x: x['t_s']):
        identity = (r['segment_id'], tuple(r['track_ids']))
        if previous is not None and (identity != previous[0] or r['t_s']-previous[1] > .4):
            history.clear(); active = False; last_warning = -math.inf
        previous = (identity, r['t_s'])
        if r['risk_scores'] is None:
            history.clear(); active = False
            continue
        history.append(r['risk_scores'][2] >= threshold)
        high = len(history) == 3 and sum(history) >= 2
        if high and not active and r['t_s']-last_warning >= 5.:
            warnings.append(r['t_s']); last_warning = r['t_s']
        active = high
    return warnings


def continuous_report(records, rows, threshold):
    grouped = defaultdict(list)
    for r in records:
        grouped[r['source_id']].append(r)
    per_source = []
    for row in rows:
        review = row.get('review')
        if not review:
            continue
        source_records = grouped[row['source_id']]
        warning_times = warning_episodes(source_records, threshold)
        contact = review['contact_s'] if review['contact_state'] == 'confirmed_visible' else None
        event = contact is not None
        first_warning = warning_times[0] if warning_times else None
        first_lead = contact-first_warning if event and first_warning is not None else None
        true_times = [t for t in warning_times if contact is not None and 1.-1e-8 <= contact-t <= 3.+1e-8]
        # Annotations define evaluation periods, never the inference decisions.
        false = [t for t in warning_times if covered(review['coverage_s'], t) and
                 (contact is None or t < contact-3.)]
        normal = row.get('purpose') == 'normal_hours'
        hours = sum(b-a for a, b in review['coverage_s'])/3600 if normal else 0.
        per_source.append(dict(source_id=row['source_id'], source_group=row['source_group'], event=int(event),
            detected=int(bool(true_times)), lead_s=contact-min(true_times) if true_times else None,
            first_warning_s=first_warning, first_warning_lead_s=first_lead,
            first_warning_detected=int(first_lead is not None and 1.-1e-8 <= first_lead <= 3.+1e-8),
            premature_first_warning=int(first_lead is not None and first_lead > 3.+1e-8),
            false_warnings=len(false), normal_false_warnings=len(false) if normal else 0,
            normal_hours=hours, warning_times_s=warning_times,
            late_warnings=sum(contact is not None and 0 <= contact-t < 1. for t in warning_times),
            decisions=len(source_records), usable=sum(r['valid_pose'] for r in source_records),
            warning_state_fraction=float(np.mean([r['risk_scores'] is not None and r['risk_scores'][2] >= threshold
                                                 for r in source_records])) if source_records else 0.))
    total = sum(r['event'] for r in per_source); detected = sum(r['detected'] for r in per_source)
    hours = sum(r['normal_hours'] for r in per_source)
    fp = sum(r['normal_false_warnings'] for r in per_source)
    decisions = sum(r['decisions'] for r in per_source)
    leads = [r['lead_s'] for r in per_source if r['lead_s'] is not None]
    first_detected = sum(r['first_warning_detected'] for r in per_source)
    return dict(events=total, detected=detected, event_recall=detected/total if total else None,
        first_warning_detected=first_detected,
        first_warning_recall=first_detected/total if total else None,
        premature_first_warnings=sum(r['premature_first_warning'] for r in per_source),
        normal_hours=hours, normal_false_warnings=fp, false_warnings_per_hour=fp/hours if hours else None,
        false_warnings_all_contexts=sum(r['false_warnings'] for r in per_source),
        usable_coverage=sum(r['usable'] for r in per_source)/decisions if decisions else None,
        median_qualifying_lead_s=float(np.median(leads)) if leads else None,
        threshold=float(threshold), per_source=per_source,
        note='First warning per episode; two-of-three decisions; 5s cooldown. Unobservable events count as missed.')


def select_threshold(records, rows, max_false_per_hour=1.):
    choices = []
    for threshold in np.r_[np.linspace(0., 1., 101), 1.000001]:
        report = continuous_report(records, rows, float(threshold))
        fph = report['false_warnings_per_hour']
        if fph is None or fph <= max_false_per_hour:
            choices.append(report)
    best = max(choices, key=lambda r: (r['first_warning_recall'] or 0.,
        r['event_recall'] or 0., -(r['false_warnings_per_hour'] or 0.), r['threshold']))
    return dict(threshold=best['threshold'], development=best,
        policy=dict(source='development_only', selection_metric='first_warning_recall',
                    grid_points=102, maximum_false_warnings_per_hour=max_false_per_hour,
                    required_normal_hours=2., warning_confirmation='two_of_three', cooldown_s=5.),
        budget_supported=best['normal_hours'] >= 2. and best['events'] > 0,
        operational_alerts_enabled=False)


def classification_report(records):
    result = {}
    def utterances(values):
        grouped = {}
        for r in values:
            key = r.get('verbal_key') or (r['source_id'], r.get('speech_end_s', r['t_s']))
            if key not in grouped or r['t_s'] > grouped[key]['t_s']:
                grouped[key] = r
        return list(grouped.values())
    for head, col, key in (('physical', 1, 'physical_score'), ('verbal', 2, 'verbal_score')):
        valid = [r for r in records if r['target_mask'][col] and r[key] is not None]
        if head == 'verbal':
            valid = utterances(valid)
        result[head] = binary_metrics([r['targets'][col] for r in valid], [r[key] for r in valid])
    for horizon in (1, 2, 3):
        valid = [r for r in records if r['target_mask'][0] and r['risk_scores'] is not None]
        result[f'contact_within_{horizon}s'] = binary_metrics(
            [int(0 < r['targets'][0] <= horizon) for r in valid], [r['risk_scores'][horizon-1] for r in valid])
    result['verbal_by_language'] = {}
    for language in ('si', 'ta', 'en'):
        selected = utterances([r for r in records if r['language'] == language and r['target_mask'][2] and r['verbal_score'] is not None])
        report = binary_metrics([r['targets'][2] for r in selected], [r['verbal_score'] for r in selected])
        report['sources'] = len({r['source_group'] for r in selected})
        report['unit'] = 'latest available causal prefix per reviewed utterance'
        report['evidence_status'] = ('pilot_both_classes' if len({r['targets'][2] for r in selected}) == 2 else 'insufficient_evidence')
        result['verbal_by_language'][language] = report
    return result


def paired_bootstrap(current, reference, repetitions=1000, seed=73):
    def groups(report):
        result = defaultdict(lambda: np.zeros(3))
        for row in report['per_source']:
            result[row['source_group']] += [row['detected'], row['first_warning_detected'], row['event']]
        return result
    first, second = groups(current), groups(reference)
    if set(first) != set(second):
        raise ValueError('Paired comparison requires identical parent source groups')
    names = sorted(first)
    for name in names:
        if first[name][2] != second[name][2]:
            raise ValueError('Paired comparison event denominators differ')
    rng = np.random.default_rng(seed); differences = []; first_differences = []
    for _ in range(repetitions):
        chosen = rng.choice(names, size=len(names), replace=True)
        a = sum((first[k] for k in chosen), np.zeros(3)); b = sum((second[k] for k in chosen), np.zeros(3))
        if a[2] and b[2]:
            differences.append(a[0]/a[2]-b[0]/b[2])
            first_differences.append(a[1]/a[2]-b[1]/b[2])
    interval = np.percentile(differences, [2.5, 97.5]).tolist() if differences else None
    first_interval = np.percentile(first_differences, [2.5, 97.5]).tolist() if first_differences else None
    return dict(repetitions=repetitions, valid_repetitions=len(differences), source_groups=len(names),
        event_recall_gain=(current['event_recall']-reference['event_recall']) if current['events'] else None,
        first_warning_recall_gain=(current['first_warning_recall']-reference['first_warning_recall'])
            if current['events'] else None,
        paired_source_bootstrap_95=interval, first_warning_paired_source_bootstrap_95=first_interval,
        established_improvement=bool(first_interval and first_interval[0] > 0))
