"""Freeze source-grouped RWF training-only benign contexts; no onset labels invented."""

import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path

import cv2
import numpy as np

from src.contact_gpu_inputs import archive_context
from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked, perceptual_signature


PREFIX = 'rwf2000_train:'


def source_group(path):
    stem = path.stem
    original, separator, suffix = stem.rpartition('_')
    return PREFIX+(original if separator and suffix.isdigit() else stem)


def frame_overlap(a, b):
    # Duration-independent sparse screen catches matches that the original
    # whole-recording equality check cannot. This is not exhaustive crop matching.
    if min(a['textured_frames'], b['textured_frames']) < 6:
        return False
    return sum(min((int(x, 16)^int(y, 16)).bit_count() for y in b['hashes']) <= 3
        for x in a['hashes']) >= 3


def prepare(args):
    locked = load_locked(args.locked)
    known_hashes = {row['content_sha256'] for row in locked}
    known_signatures = list(json.loads(args.locked.with_name('video_fingerprints.json').read_text()).values())
    # Screen external media identity only; external labels are not read here.
    external_signatures = [perceptual_signature(path) for path in sorted(args.redid.glob('*.avi'))]
    paths = sorted(args.data.glob('*.avi'), key=lambda path: hash_bytes(('rwf-negative-v1:'+path.name).encode()).digest())
    selected, rejected, groups = [], [], set()
    for path in paths:
        group = source_group(path)
        if group in groups:
            continue
        digest = sha256(path)
        signature = perceptual_signature(path)
        if digest in known_hashes or any(frame_overlap(signature, prior)
                for prior in known_signatures+external_signatures+[row['signature'] for row in selected]):
            rejected.append(dict(file=path.name, reason='exact_or_sparse_perceptual_overlap'))
            continue
        if not 4. <= signature['duration_s'] <= 6.:
            rejected.append(dict(file=path.name, reason='unexpected_duration'))
            continue
        selected.append(dict(path=str(path.resolve()), group=group, sha256=digest, signature=signature))
        groups.add(group)
        if len(selected) == args.sources:
            break
    if len(selected) != args.sources:
        raise ValueError('Insufficient independent eligible RWF training negative sources')
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'roster.json', dict(selected=selected, rejected=rejected,
        data_root=str(args.data.resolve()), locked_manifest_sha256=sha256(args.locked),
        label_source='Existing RWF-2000 train/NonFight directory; weak clip-level publisher class',
        screen='Exact UBI hashes and sparse duration-independent frame hashes; not exhaustive temporal crop deduplication',
        verified_labels=False, locked_test_videos_opened=0))
    rgb = args.out/'rgb'
    rgb.mkdir()
    contexts = []
    for number, row in enumerate(selected):
        path = Path(row['path'])
        cap = cv2.VideoCapture(str(path))
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if fps < 8. or count < 25:
            raise ValueError('RWF timeline cannot supply eight distinct causal frames')
        indices = np.unique(np.floor(np.arange(0., count/fps, .4)*fps).astype(np.int64))
        indices = indices[indices < count]
        records = [dict(t_s=float(index/fps), segment_id=0, ids=[], score=None,
            source_frame_number=int(index), train_target=0) for index in indices]
        key = f'rwf_negative_{number:03d}'
        source = dict(video_id=key, video=str(path), content_sha256=row['sha256'])
        archive_context(rgb, {key: 'auxiliary_fit'}, source, {},
            dict(segment_id=np.zeros(len(indices), np.int32), frame_index=indices),
            dict(source_fps=fps, source_frames=count), records)
        contexts.append(dict(video_id=key, group=row['group'], role='fit', records=records,
            start=0., end=count/fps, duration=count/fps, onset=None,
            label_status='weak_scene_negative', rgb_sha256=sha256(rgb/f'{key}.npz'),
            source_file=str(path), source_sha256=row['sha256']))
        print(key, path.name, len(records), flush=True)
    write_json(args.out/'benchmark.json', dict(schema='c3_vjepa_contact_input_v1', dataset='RWF-2000',
        roster_sha256=sha256(args.out/'roster.json'), contexts=contexts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/dataset/RWF-2000/train/NonFight'))
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--redid', type=Path, default=Path('outputs/first_contact_full_v1/redid'))
    parser.add_argument('--sources', type=int, default=12)
    parser.add_argument('--out', type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.data.resolve() != Path('data/dataset/RWF-2000/train/NonFight').resolve() or arguments.sources <= 0:
        parser.error('Use existing RWF training NonFight sources and a positive source count')
    prepare(arguments)
