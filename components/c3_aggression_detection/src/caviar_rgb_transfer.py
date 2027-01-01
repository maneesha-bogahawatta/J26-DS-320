"""Frozen RGB versus ST-GCN CAVIAR activity-boundary diagnostic.

CAVIAR fighting-state onset is not verified first physical contact. No model
fitting, threshold selection, or locked-test access occurs in this script.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from src.compare_first_contact import replay
from src.contact_gpu_inputs import archive_context
from src.cpu_early_fusion import features_for
from src.foundation_io import sha256, write_json
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS


def contexts_for(manifest, raw_dir, pose_dir, rgb_dir):
    contexts, labels, pose_scores = [], {}, []
    for scene in manifest['scenes']:
        name = scene['scenario']
        video = raw_dir / f'{name}.mpg'
        if sha256(video) != scene['video_sha256']:
            raise ValueError(f'CAVIAR source changed: {name}')
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if abs(fps-scene['fps']) > 1e-5 or count != scene['video_frames']:
            raise ValueError(f'CAVIAR timebase changed: {name}')
        with (pose_dir/name/'scores.csv').open(newline='') as stream:
            pose = list(csv.DictReader(stream))
        start, end = scene['scored_range_s']
        frames = np.arange(round(start*fps), round(end*fps), 10, dtype=np.int64)
        if len(frames) != 20 or len(pose) != 40:
            raise ValueError(f'Unexpected score grid: {name}')
        records, values = [], []
        for frame in frames:
            t = round(int(frame)/fps, 6)
            match = [row for row in pose if abs(float(row['t_s'])-t) < 1e-5]
            if len(match) != 1:
                raise ValueError(f'Pose score has no exact time match: {name} {t}')
            row = match[0]
            value = float(row['weak_onset_score']) if row['valid_pose'] == 'True' and row['weak_onset_score'] else None
            records.append(dict(t_s=t, segment_id=0, ids=[], score=value,
                                source_frame_number=int(frame), train_target=None))
            values.append(value)
        source = dict(video_id=name, video=str(video), content_sha256=scene['video_sha256'])
        arrays = dict(segment_id=np.zeros(len(frames), np.int32), frame_index=frames)
        metadata = dict(source_fps=fps, source_frames=count)
        archive_context(rgb_dir, {name: 'external_evaluation'}, source, {}, arrays, metadata, records)
        contexts.append(dict(video_id=name, group=f'CAVIAR_{name}', role='external_evaluation',
                             start=float(start), end=float(end), duration=count/fps, onset=None,
                             records=[{k: row[k] for k in ('t_s', 'segment_id', 'ids', 'score', 'train_target')}
                                      for row in records], rgb_sha256=sha256(rgb_dir/f'{name}.npz'),
                             source_sha256=scene['video_sha256'],
                             label_status='publisher_fighting_state_not_first_contact'))
        onset = scene.get('fight_state_onset_s')
        labels[name] = dict(kind='caviar_fighting_state_proxy' if onset is not None else 'caviar_meeting_control',
                            contact_s=onset, frame_interval_s=1/fps)
        pose_scores.append(values)
    return contexts, labels, pose_scores


def run(out, manifest_path, pose_dir):
    manifest = json.loads(manifest_path.read_text())
    if manifest['schema'] != 'c3_caviar_pilot_audit_v1' or manifest['locked_test_used'] is not False:
        raise ValueError('Invalid CAVIAR receipt')
    frozen_path = Path('outputs/cpu_temporal_pairwise_final_v1/trials/mean_ranking_control.pt')
    frozen = torch.load(frozen_path, weights_only=True, map_location='cpu')
    original = Path('outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json')
    if frozen['input_sha256'] != sha256(original):
        raise ValueError('Frozen head training provenance changed')
    baseline_path = Path('weights/baseline_weak_onset_guarded_v1.pt')
    checkpoint = torch.load(baseline_path, weights_only=True, map_location='cpu')
    if sha256(baseline_path) != manifest['scenes'][0]['checkpoint_sha256']:
        raise ValueError('Baseline checkpoint changed')
    out.mkdir(parents=True, exist_ok=False)
    rgb = out/'inputs/rgb'
    rgb.mkdir(parents=True)
    contexts, labels, pose_scores = contexts_for(manifest, manifest_path.parent/'raw', pose_dir, rgb)
    inputs = out/'inputs/benchmark.json'
    write_json(inputs, dict(schema='c3_vjepa_contact_input_v1', contexts=contexts))
    base = Path('outputs/first_contact_full_v1')
    deps = str((base/'vjepa_deps').resolve())
    features = out/'features'
    bootstrap = ('import runpy,sys; '
                 'sys.path.insert(0,sys.argv.pop(1)); '
                 "runpy.run_path('src/vjepa21_extract.py',run_name='__main__')")
    subprocess.run([sys.executable, '-B', '-c', bootstrap, deps, '--inputs', str(rgb.parent),
                    '--repo', str(base/'meta_vjepa2'), '--weights',
                    str(base/'vjepa21_encoder_range.safetensors'), '--out', str(features),
                    '--device', 'cpu', '--crop-size', '128', '--batch-size', '4'],
                   check=True)
    receipt = json.loads((features/'encoding.json').read_text())
    if receipt['input_manifest_sha256'] != sha256(inputs) or any(
            receipt[key] != frozen['encoding'][key] for key in ENCODER_FIELDS):
        raise ValueError('Frozen RGB encoder provenance mismatch')
    head = LinearReadout(frozen['state']['mean'].numel()).eval()
    head.load_state_dict(frozen['state'])
    rgb_scores = forecasts(contexts, head, features, receipt,
                           feature_loader=lambda c, d, r: features_for(c, d, r, pose=False))
    baseline, baseline_timeline = replay(contexts, pose_scores, labels, checkpoint['thresholds'][0],
                                         scene_identity=True)
    candidate, candidate_timeline = replay(contexts, rgb_scores, labels, frozen['threshold'],
                                           scene_identity=True)
    write_json(out/'result.json', dict(schema='c3_caviar_frozen_rgb_transfer_v1',
        label_status='publisher_fighting_state_not_verified_first_contact',
        metric_warning='contact_* fields inherited from replay API mean fighting-state boundary only here',
        locked_test_used=False, fitted_on_caviar=False, threshold_tuned_on_caviar=False,
        manifest_sha256=sha256(manifest_path), baseline_checkpoint_sha256=sha256(baseline_path),
        frozen_head_sha256=sha256(frozen_path), input_manifest_sha256=sha256(inputs),
        encoder_receipt_sha256=sha256(features/'encoding.json'),
        decision_step_s=.4, baseline=baseline, frozen_rgb=candidate))
    write_json(out/'timelines.json', dict(baseline=baseline_timeline, frozen_rgb=candidate_timeline))
    print(json.dumps({k: {m: v[m] for m in ('contact_hits', 'contact_sources',
        'negative_false_alarms', 'negative_hours')} for k, v in
        [('baseline', baseline), ('frozen_rgb', candidate)]}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/caviar_pilot_v1/audit.json'))
    parser.add_argument('--pose-dir', type=Path, default=Path('outputs/caviar_pose_recovery_v1'))
    parser.add_argument('--out', type=Path, default=Path('outputs/caviar_rgb_transfer_v1'))
    torch.set_num_threads(4)
    args = parser.parse_args()
    run(args.out, args.manifest, args.pose_dir)
