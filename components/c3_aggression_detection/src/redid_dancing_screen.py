"""Replay a frozen RGB contact head on publisher dancing-control recordings."""

import argparse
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
from src.redid_rgb_contact_pilot import causal_change
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS


BASE = Path('outputs/first_contact_full_v1')
HEAD = Path('outputs/redid_rgb_contact_pilot_v2/experimental_head.pt')
VIDEOS = Path('data/redid_dancing_controls_v1')
NAMES = tuple(f'dancing_{i:03d}_small' for i in range(1, 5))


def prepare(out, *, names=NAMES, videos=VIDEOS, label_status='publisher_dancing_control'):
    rgb = out/'inputs/rgb'
    rgb.mkdir(parents=True)
    contexts = []
    for key in names:
        video = videos/(key+'.avi')
        if not video.is_file():
            raise FileNotFoundError(video)
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if fps <= 0 or count <= 0:
            raise ValueError(f'Invalid dancing video timebase: {key}')
        indices = sorted({min(count-1, round(t*fps)) for t in np.arange(0, count/fps, .4)})
        records = [dict(t_s=float(frame/fps), segment_id=0, ids=[], score=None,
                        source_frame_number=frame, train_target=None) for frame in indices]
        digest = sha256(video)
        archive_context(rgb, {key: 'external_evaluation'},
                        dict(video_id=key, video=str(video), content_sha256=digest), {},
                        dict(frame_index=np.asarray(indices, np.int64),
                             segment_id=np.zeros(len(indices), np.int32)),
                        dict(source_fps=fps, source_frames=count), records)
        contexts.append(dict(video_id=key, group=key, role='external_evaluation',
                             start=0., end=count/fps, duration=count/fps, onset=None,
                             records=[{k: row[k] for k in ('t_s', 'segment_id', 'ids', 'score', 'train_target')}
                                      for row in records], rgb_sha256=sha256(rgb/(key+'.npz')),
                             source_sha256=digest, label_status=label_status))
    write_json(out/'inputs/benchmark.json',
               dict(schema='c3_vjepa_contact_input_v1', contexts=contexts))
    return contexts


def run(out):
    frozen = torch.load(HEAD, weights_only=True, map_location='cpu')
    source_manifest = BASE/'colab_bundle/gpu_inputs/benchmark.json'
    if frozen['source_manifest_sha256'] != sha256(source_manifest):
        raise ValueError('Frozen experimental head provenance changed')
    out.mkdir(parents=True, exist_ok=False)
    contexts = prepare(out)
    deps = str((BASE/'vjepa_deps').resolve())
    bootstrap = ('import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); '
                 "runpy.run_path('src/vjepa21_extract.py',run_name='__main__')")
    subprocess.run([sys.executable, '-B', '-c', bootstrap, deps, '--inputs', str(out/'inputs'),
                    '--repo', str(BASE/'meta_vjepa2'), '--weights',
                    str(BASE/'vjepa21_encoder_range.safetensors'), '--out', str(out/'features'),
                    '--device', 'cpu', '--crop-size', '128', '--batch-size', '4'], check=True)
    receipt = json.loads((out/'features/encoding.json').read_text())
    original = json.loads((BASE/'cpu128_embeddings/encoding.json').read_text())
    if (receipt['input_manifest_sha256'] != sha256(out/'inputs/benchmark.json')
            or any(receipt[k] != original[k] for k in ENCODER_FIELDS)):
        raise ValueError('RGB encoder provenance differs from fitted head')
    head = LinearReadout(frozen['state']['mean'].numel()).eval()
    head.load_state_dict(frozen['state'])
    scores = forecasts(contexts, head, out/'features', receipt,
                       feature_loader=lambda c, d, r: features_for(c, d, r, pose=False))
    labels = {key: dict(kind='publisher_dancing_control', contact_s=None) for key in NAMES}
    raw, timeline = replay(contexts, scores, labels, frozen['threshold'], scene_identity=True)
    change, change_timeline = replay(contexts, causal_change(contexts, scores), labels, .06,
                                     scene_identity=True)
    write_json(out/'results.json', dict(schema='c3_redid_dancing_screen_v1',
        label_status='publisher_dancing_not_exhaustively_contact_reviewed',
        fitting=False, threshold_tuning=False, locked_test_used=False,
        head_sha256=sha256(HEAD), input_sha256=sha256(out/'inputs/benchmark.json'),
        encoder_sha256=sha256(out/'features/encoding.json'), raw=raw, causal_change=change))
    write_json(out/'timelines.json', dict(raw=timeline, causal_change=change_timeline))
    print(json.dumps(dict(raw_alerts=raw['negative_false_alarms'],
                          change_alerts=change['negative_false_alarms'],
                          hours=raw['negative_hours'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/redid_dancing_screen_v1'))
    torch.set_num_threads(4)
    run(parser.parse_args().out)
