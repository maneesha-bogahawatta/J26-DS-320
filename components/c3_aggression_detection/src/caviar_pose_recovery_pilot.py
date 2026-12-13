"""Recheck a fixed CAVIAR pilot with previously selected generic pose settings.

This is an auxiliary, publisher-activity-state diagnostic, not verified contact
ground truth. It never trains, tunes thresholds, or opens the locked test set.
"""

import argparse
import json
from pathlib import Path

import torch

from src.foundation_io import sha256, video_id, write_csv, write_json
from src.pose_sequences import extract_video, load_cache
from src.pose_dataset import sequence_window
from src.predict_advanced import score_cache


def coverage_only_records(cache):
    """Apply the frozen runtime's pose gate without running an incompatible model."""
    arrays, _ = load_cache(cache)
    records = []
    previous = float('-inf')
    for index, t in enumerate(arrays['t']):
        if t-previous < .2-1e-8:
            continue
        previous = t
        sample = sequence_window(arrays, index)
        joints = int(sample['observed_mask'][-1].sum(0).max())
        valid = bool(sample['temporal_mask'].sum() >= 8 and sample['quality'] >= .45 and joints >= 6)
        records.append({'t_s': float(t), 'valid_pose': valid, 'quality': float(sample['quality']),
                        'current_observed_joints': joints})
    return records


def run(manifest_path, output, checkpoint, weights=Path('yolo11n-pose.pt'), reference=None,
        coverage_only=False):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'c3_caviar_pilot_audit_v1' or manifest.get('locked_test_used') is not False:
        raise ValueError('Expected the frozen CAVIAR activity-state pilot receipt')
    checkpoint_hash = sha256(checkpoint)
    if len(manifest['scenes']) != 6 or any(s['checkpoint_sha256'] != checkpoint_hash for s in manifest['scenes']):
        raise ValueError('The baseline checkpoint or six-source cohort changed')
    weight_hash = sha256(weights)
    contract = torch.load(checkpoint, weights_only=True, map_location='cpu')['feature_contract']
    if weight_hash != contract['weights_sha256'] and not coverage_only:
        raise ValueError('Different pose weights require --coverage-only; the ST-GCN feature contract cannot be bypassed')
    previous = None
    if reference is not None:
        previous = json.loads(reference.read_text())
        if (previous.get('manifest_sha256') != sha256(manifest_path)
                or previous.get('checkpoint_sha256') != checkpoint_hash
                or [r['scenario'] for r in previous['scenes']] != [s['scenario'] for s in manifest['scenes']]):
            raise ValueError('Reference scores are not from the same sources and checkpoint')
    raw = manifest_path.parent/'raw'
    verified = []
    for scene in manifest['scenes']:
        name = scene['scenario']
        video = raw/f'{name}.mpg'
        xml = raw/('fcgt.xml' if name == 'Fight_Chase' else
                   'fra1gt.xml' if name == 'Fight_RunAway1' else
                   'fra2gt.xml' if name == 'Fight_RunAway2' else
                   'fomdgt1.xml' if name == 'Fight_OneManDown' else
                   'mwt1gt.xml' if name == 'Meet_WalkTogether1' else 'mwt2gt.xml')
        if sha256(video) != scene['video_sha256'] or sha256(xml) != scene['xml_sha256']:
            raise ValueError(f'Publisher media or XML changed: {name}')
        verified.append((scene, video))
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for number, (scene, video) in enumerate(verified):
        name = scene['scenario']
        first, last = scene['scored_range_s']
        source = {'video': str(video), 'video_id': video_id(video), 'content_sha256': scene['video_sha256']}
        cache, _ = extract_video(source, output/name/'pose_cache', weights=weights, start=first, end=last,
                                 detection_confidence=.10, image_size=960)
        scene_dir = output/name
        if coverage_only:
            records = coverage_only_records(cache)
            alerts = None
            valid_decisions = sum(r['valid_pose'] for r in records)
            write_csv(scene_dir/'coverage.csv', records)
        else:
            records, alerts, _, _, timing = score_cache(checkpoint, cache, research_alerts=True,
                expected_source={'video_id': source['video_id'], 'source_sha256': scene['video_sha256']})
            valid_decisions = timing['valid_decisions']
            write_csv(scene_dir/'scores.csv', records)
            write_json(scene_dir/'alerts.json', {'alerts': alerts, 'verified_contact_warning': False})
        onset = scene.get('fight_state_onset_s')
        eligible = [r for r in records if onset is not None and 1 <= onset-r['t_s'] <= 3]
        timely = [r for r in alerts if onset is not None and 1 <= onset-r['t_s'] <= 3] if alerts is not None else None
        prior = previous['scenes'][number] if previous else None
        result = {'scenario': name, 'source_sha256': scene['video_sha256'], 'cache_sha256': sha256(cache),
                  'cache_path': str(cache), 'old_detector': prior['new_detector'] if prior else {'confidence': .25, 'image_size': 640},
                  'new_detector': {'confidence': .10, 'image_size': 960, 'weights_sha256': weight_hash},
                  'old_usable': prior['new_usable'] if prior else scene['usable_scores'],
                  'new_usable': valid_decisions,
                  'decisions': len(records), 'old_research_alerts': prior['new_research_alerts'] if prior else scene['research_alerts'],
                  'new_research_alerts': len(alerts) if alerts is not None else None, 'fight_state_onset_s': onset,
                  'old_usable_1_to_3_s': prior['new_usable_1_to_3_s'] if prior else scene.get('usable_1_to_3_s_decisions'),
                  'new_usable_1_to_3_s': sum(r['valid_pose'] for r in eligible),
                  'old_alerts_1_to_3_s': prior['new_alerts_1_to_3_s'] if prior else scene.get('research_alerts_1_to_3_s'),
                  'new_alerts_1_to_3_s': len(timely) if timely is not None and onset is not None else None}
        results.append(result)
        print(name, 'usable', result['old_usable'], '->', result['new_usable'],
              'alerts', result['old_research_alerts'], '->', result['new_research_alerts'], flush=True)
    write_json(output/'comparison.json', {
        'schema': 'c3_caviar_pose_recovery_comparison_v1', 'manifest_sha256': sha256(manifest_path),
        'checkpoint_sha256': checkpoint_hash, 'pose_weights_sha256': weight_hash,
        'reference_sha256': sha256(reference) if reference else None,
        'label_status': 'publisher_activity_state_not_first_contact',
        'selection': 'Fixed .10/960 detector settings; pose model compared without CAVIAR fitting or threshold tuning',
        'coverage_only': coverage_only, 'locked_test_used': False, 'scenes': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/caviar_pilot_v1/audit.json'))
    parser.add_argument('--checkpoint', type=Path, default=Path('weights/baseline_weak_onset_guarded_v1.pt'))
    parser.add_argument('--weights', type=Path, default=Path('yolo11n-pose.pt'))
    parser.add_argument('--reference', type=Path, help='Prior comparison.json for paired pose-model comparison')
    parser.add_argument('--coverage-only', action='store_true',
                        help='Compare pose coverage only; required when pose weights differ from the ST-GCN feature contract')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.out, args.checkpoint, args.weights, args.reference, args.coverage_only)
