"""Compare research models against published Re-DID contact times and UBI controls."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import cv2
import torch

from src.advanced_experiment import SCHEMA, build_model
from src.early_onset_cohort import load_index
from src.early_onset_experiment import collect
from src.fetch_redid_sample import annotations
from src.foundation_io import read_csv, sha256, write_csv, write_json
from src.lock_splits import load_locked, perceptual_signature, similar
from src.pose_sequences import extract_video
from src.predict_advanced import CausalDecision


STEP_S = .4
CHECKPOINT = 'weights/baseline_weak_onset_guarded_v1.pt'
POSE_MODEL = 'outputs/early_onset_ubi_v1/fit/candidate.pt'
LOCKED = 'data/foundation/v1/ubi_locked.csv'
CONTROL_INDICES = ('data/pose_cache/advanced_v1/val_index.json',
    'outputs/early_onset_ubi_v1/fresh_validation/val_index.json', 'outputs/fight_system_v1/extra_cohort/val_index.json')


def baseline(locked, checkpoint_path, pose_path):
    current = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    transfer = torch.load(pose_path, map_location='cpu', weights_only=True)
    if (current['schema'] != SCHEMA or current['locked_manifest_sha256'] != sha256(locked)
            or not current['research_alert_heads_enabled'][0] or current['research_alert_heads_enabled'][1]
            or transfer['source_checkpoint_sha256'] != sha256(checkpoint_path)
            or transfer['feature_contract'] != current['feature_contract']):
        raise ValueError('Expected the guarded current model and its existing frozen pose feature extractor')
    state = build_model(transfer['variant']).eval()
    state.load_state_dict(transfer['state'], strict=True)
    return state, current


def external_sources(args, locked_rows):
    release = json.loads((args.videos/'download.json').read_text())
    if release['annotation_sha256'] != sha256(args.annotations):
        raise ValueError('Annotation ZIP does not match the publisher archive receipt')
    ground_truth = annotations(args.annotations)
    contact_table = {}
    if args.contact_table:
        for label in read_csv(args.contact_table):
            if label['source'] in contact_table:
                raise ValueError(f"Repeated source in contact table: {label['source']}")
            if label['first_contact_frame']:
                contact_table[label['source']] = (int(label['first_contact_frame']), float(label['first_contact_s']))
        if set(contact_table) != set(ground_truth) or any(
                frame != ground_truth[key][0][0] or not math.isfinite(seconds) or seconds < 0
                for key, (frame, seconds) in contact_table.items()):
            raise ValueError('The contact table differs from the official first-contact annotation set')
    exact_ubi = {row['content_sha256'] for row in locked_rows}
    known_fingerprints = json.loads(args.locked.with_name('video_fingerprints.json').read_text())
    rows, entries, labels, excluded = {}, {}, {}, []
    for item in release['members']:
        name = Path(item['file'])
        if name.name != item['file'] or name.suffix != '.avi':
            raise ValueError('Expected a video filename from the publisher archive')
        path, key = args.videos/name, name.stem
        digest = sha256(path)
        point = ground_truth[key][0][0]
        if digest != item['sha256'] or point != item['first_contact_frame']:
            raise ValueError(f'Video or annotation changed: {key}')
        signature = perceptual_signature(path)
        if digest in exact_ubi or any(similar(signature, other) for other in known_fingerprints.values()):
            excluded.append(dict(source=key, reason='exact_or_aligned_perceptual_duplicate'))
            continue
        capture = cv2.VideoCapture(str(path))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        if fps <= 0 or not 0 < point < count:
            raise ValueError(f'Published contact frame outside valid media: {key}')
        contact = contact_table[key][1] if contact_table else point/fps
        if not math.isclose(contact, point/fps, abs_tol=1./fps):
            raise ValueError(f'Published contact seconds disagree with source timebase: {key}')
        if contact < 4. or count/fps <= contact:
            excluded.append(dict(source=key, reason='insufficient_pre_contact_context', contact_frame=point, fps=fps))
            continue
        row = dict(video_id=key, video=str(path), intervals='[]', duration_s=count/fps, leakage_group=key,
            content_sha256=digest)
        # Comparison context is anchored once, solely for dataset construction.
        # The foreground model receives only causal RGB/pose data at each cutoff.
        start, end = max(0., contact-6.5), min(count/fps, contact+1.5)
        cache, _ = extract_video(row, args.out/'pose', start=start, end=end)
        rows[key] = row
        entries[key] = dict(path=str(cache), cache_sha256=sha256(cache), source_sha256=digest)
        labels[key] = dict(contact_s=contact, frame_interval_s=1/fps, contact_frame=point, kind='redid_contact')
        known_fingerprints[key] = signature
        print(f'Prepared contact context {key} at {contact:.3f}s', flush=True)
    return rows, entries, labels, excluded


def control_sources(locked, locked_hash, indices):
    val = {row['video_id']: row for row in locked if row['split'] == 'val'}
    rows, entries, labels, groups = {}, {}, {}, set()
    for index in indices:
        for key, entry in sorted(load_index(index, locked_hash, val, 'val').items()):
            row = val[key]
            if (row['annotation_status'] != 'weak' or json.loads(row['intervals']) or key.startswith('f_')
                    or row['leakage_group'] in groups):
                continue
            groups.add(row['leakage_group'])
            rows[key] = row
            entries[key] = entry
            labels[key] = dict(contact_s=None, kind='ubi_no_fight_control')
    return rows, entries, labels


def replay(contexts, predictions, labels, threshold, *, policy_config=None, scene_identity=False):
    results, timeline, leads = [], [], []
    for context, values in zip(contexts, predictions, strict=True):
        source = context['video_id']
        label = labels[source]
        contact = label['contact_s']
        policy = CausalDecision((threshold, 1.000001), **(policy_config or {}))
        emitted = []
        for row, value in zip(context['records'], values, strict=True):
            t = row['t_s']
            status, smoothed, alert = policy.update(t, (value, 0.) if value is not None else None, value is not None,
                row['segment_id'], None if scene_identity else row.get('ids', []))
            if alert:
                emitted.append(t)
            timeline.append(dict(source=source, kind=label['kind'], t_s=t, score=value, warning=alert,
                smoothed_score=float(smoothed[0]) if smoothed is not None else None, status=status,
                identity_reset=policy.audit['identity_reset'], suppression=policy.audit['notification_suppression_reason']))
        nominal = [contact-t for t in emitted if 1.-1e-6 <= contact-t <= 3.+1e-6] if contact is not None else []
        # Conservative sensitivity check for uncertain 0/1-based frame indexing.
        safe = [lead for lead in nominal if 1.+label['frame_interval_s'] <= lead <= 3.-label['frame_interval_s']]
        if nominal:
            leads.append(max(nominal))
        results.append(dict(source=source, start_s=context['start'], end_s=context['end'], **label,
            covered=sum(value is not None for value in values), decisions=len(values), warnings=emitted,
            hit=bool(nominal) if contact is not None else None, conservative_hit=bool(safe) if contact is not None else None,
            off_window_warnings=len(emitted)-len(nominal) if contact is not None else None))
    positives = [row for row in results if row['contact_s'] is not None]
    controls = [row for row in results if row['contact_s'] is None]
    hours = sum(row['end_s']-row['start_s'] for row in controls)/3600.
    false_alarms = sum(len(row['warnings']) for row in controls)
    hits = sum(row['hit'] for row in positives)
    return dict(threshold=threshold, contact_sources=len(positives), contact_hits=hits,
        contact_recall_1_to_3_s=hits/len(positives) if positives else None,
        conservative_contact_hits=sum(row['conservative_hit'] for row in positives),
        median_lead_s=median(leads) if leads else None,
        off_window_warnings=sum(row['off_window_warnings'] for row in positives),
        negative_sources=len(controls), negative_hours=hours, negative_false_alarms=false_alarms,
        false_alarms_per_control_hour=false_alarms/hours if hours else None, sources=results), timeline


def evaluate(args, attach=None):
    locked_rows = load_locked(args.locked)
    model, checkpoint = baseline(args.locked, args.checkpoint, args.pose_model)
    rows, entries, labels, excluded = external_sources(args, locked_rows)
    normal_rows, normal_entries, normal_labels = control_sources(locked_rows, sha256(args.locked), args.control_index)
    rows.update(normal_rows)
    entries.update(normal_entries)
    labels.update(normal_labels)
    contexts = collect(model, rows, entries, dict.fromkeys(rows, 'external_evaluation'), checkpoint['feature_contract'],
        step_s=STEP_S, attach_features=attach, inference_only=True)
    scores = [[float(row['baseline'][0]) if row['valid_pose'] else None for row in group['records']] for group in contexts]
    summary, timeline = replay(contexts, scores, labels, checkpoint['thresholds'][0])
    write_csv(args.out/'current_scores.csv', timeline)
    write_json(args.out/'current_summary.json', dict(current_model=summary, excluded=excluded,
        source_bundle_sha256=sha256(args.videos/'download.json'), annotation_sha256=sha256(args.annotations),
        checkpoint_sha256=sha256(args.checkpoint),
        published_contact_table_sha256=sha256(args.contact_table) if args.contact_table else None,
        source_screen='Exact hashes and aligned perceptual video signatures',
        decision_step_s=STEP_S, controls='Existing short UBI val no-fight contexts', ubi_test_used=False))
    print({key: val for key, val in summary.items() if key != 'sources'}, flush=True)
    return contexts, labels


def common_arguments(parser):
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--contact-table', type=Path)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path(LOCKED))
    parser.add_argument('--checkpoint', type=Path, default=Path(CHECKPOINT))
    parser.add_argument('--pose-model', type=Path, default=Path(POSE_MODEL))
    parser.add_argument('--control-index', nargs='+', default=CONTROL_INDICES)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    torch.set_num_threads(4)
    evaluate(parser.parse_args())
