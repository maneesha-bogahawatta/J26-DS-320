"""Separate warning policies and event metrics for the UBI fight system."""

import math

import numpy as np

from src.predict_advanced import CausalDecision


def issue(contexts, predictions, threshold, *, active=False):
    result = []
    for context, scores in zip(contexts, predictions, strict=True):
        policy = CausalDecision([1.000001, threshold] if active else [threshold, 1.000001])
        records = []
        for row, score in zip(context['records'], scores, strict=True):
            values = (0., score) if active else (score, 0.)
            status, smoothed, alert = policy.update(row['t_s'], values, score is not None, row['segment_id'])
            records.append(dict(t_s=row['t_s'], valid_pose=score is not None, candidate_status=status,
                alert_emitted=alert, score=score, smoothed=float(smoothed[int(active)]) if smoothed is not None else None))
        result.append((context, records))
    return result


def active_summary(timelines):
    events = []
    off_target = no_fight = duplicates = 0
    for context, records in timelines:
        alerts = [row['t_s'] for row in records if row['alert_emitted']]
        intervals = context['intervals']
        if not intervals:
            no_fight += len(alerts)
        matched = set()
        for start, end in intervals:
            if not any(start <= row['t_s'] < end for row in records):
                continue
            hits = [index for index, timestamp in enumerate(alerts) if start <= timestamp < end and index not in matched]
            matched.update(hits)
            duplicates += max(0, len(hits)-1)
            events.append(dict(video_id=context['video_id'], start_s=start, end_s=end, detected=bool(hits),
                detection_delay_s=alerts[hits[0]]-start if hits else None))
        off_target += len(alerts)-len(matched)
    detected = sum(event['detected'] for event in events)
    return dict(eligible_events=len(events), detected_events=detected, recall=detected/len(events) if events else None,
        off_target_notifications=off_target, no_fight_notifications=no_fight,
        duplicate_notifications=duplicates, events=events)


def within_source_onset_ranking(contexts, predictions):
    """Compare available scores in the target band to earlier scores in the same recording."""
    results = []
    opportunities = 0
    for context, scores in zip(contexts, predictions, strict=True):
        onset = context['onset']
        if onset is None:
            continue
        windows = [(onset-row['t_s'], score) for row, score in zip(context['records'], scores, strict=True)]
        near = np.array([score for gap, score in windows if 1. <= gap <= 3. and score is not None])
        far = np.array([score for gap, score in windows if gap > 3. and score is not None])
        opportunities += any(1. <= gap <= 3. for gap, _ in windows) and any(gap > 3. for gap, _ in windows)
        if not len(near) or not len(far):
            continue
        diffs = near[:, None]-far[None, :]
        results.append(dict(video_id=context['video_id'], target_windows=len(near), earlier_windows=len(far),
            pair_auroc=float(((diffs > 0) + .5*(diffs == 0)).mean())))
    values = np.asarray([row['pair_auroc'] for row in results])
    return dict(eligible_contexts=int(opportunities), scored_contexts=len(results),
        equal_source_pair_auroc=float(values.mean()) if len(values) else None, contexts=results)


def fuse_scores(branches, references, reduction):
    def shifted_logit(value, threshold):
        value = min(1.-1e-6, max(1e-6, value))
        threshold = min(1.-1e-6, max(1e-6, threshold))
        return math.log(value/(1.-value))-math.log(threshold/(1.-threshold))

    output = []
    for clips in zip(*branches, strict=True):
        rows = []
        for values in zip(*clips, strict=True):
            evidence = [shifted_logit(value, threshold) for value, threshold in zip(values, references, strict=True)
                if value is not None and threshold <= 1.]
            combined = reduction(evidence) if evidence else None
            rows.append(1./(1.+math.exp(-combined)) if combined is not None else None)
        output.append(rows)
    return output


def select_policy(contexts, predictions, reference, summarize, hits_field, *, active=False):
    options = []
    for threshold in [*np.linspace(.05, .95, 91).tolist(), 1.000001]:
        summary = summarize(issue(contexts, predictions, threshold, active=active))
        off_target = summary['off_target_notifications']
        no_fight = summary['no_fight_notifications']
        if off_target > reference['off_target_notifications'] or no_fight > reference['no_fight_notifications']:
            continue
        hits = summary[hits_field] if active else summary['one_to_three_second_check']['warned_contexts']
        options.append(((hits, -off_target, -no_fight, threshold), summary))
    return max(options, key=lambda row: row[0])
