"""Export causal image windows and paired ST-GCN scores for a Colab GPU run."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from src.compare_first_contact import STEP_S, baseline, common_arguments, evaluate
from src.early_onset_cohort import load_index
from src.early_onset_experiment import collect, onset_target
from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked
from src.rgb_onset_features import clip_plan, decode_rgb
from src.rgb_onset_pilot import sampled_fit_indices


def archive_context(root, roles, source, entry, arrays, metadata, records):
    plans = clip_plan(arrays, metadata, records)
    role = roles[source['video_id']]
    chosen = sampled_fit_indices(source, records, plans) if role == 'fit' else range(len(records))
    indices = [index for index in sorted(chosen) if plans[index] is not None]
    needed = sorted({int(frame) for index in indices for frame in plans[index]})
    destination = root/f"{source['video_id']}.npz"
    if destination.exists():
        # The export root is fresh. Existing entries here mean duplicate keys.
        raise FileExistsError(destination)
    if sha256(source['video']) != source['content_sha256']:
        raise ValueError('Source recording changed before RGB export')
    frames = decode_rgb(source['video'], needed, metadata)
    mapping = {frame: index for index, frame in enumerate(needed)}
    chunks = []
    for frame in needed:
        image = cv2.cvtColor(frames[frame].transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError('Source frame could not be encoded')
        chunks.append(jpeg)
    blob = np.concatenate(chunks) if chunks else np.empty(0, np.uint8)
    windows = np.asarray([[mapping[int(frame)] for frame in plans[index]] for index in indices], np.int32).reshape(-1, 8)
    with destination.open('xb') as stream:
        np.savez(stream, jpeg=blob, offsets=np.r_[0, np.cumsum([len(jpeg) for jpeg in chunks], dtype=np.int64)],
            clip_frames=windows, decision_indices=np.asarray(indices, dtype=np.int32))


def compact(context, root):
    key = context['video_id']
    data = dict(context, rgb_sha256=sha256(root/f'{key}.npz'))
    data['records'] = [dict(t_s=row['t_s'], segment_id=row['segment_id'], ids=row.get('ids', []),
        score=float(row['baseline'][0]) if row['valid_pose'] else None,
        train_target=onset_target(row['t_s'], context['onset'], context['duration'], training=True)
        if context['role'] == 'fit' else None) for row in context['records']]
    return data


def export(args):
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = args.out/'gpu_inputs'
    inputs.mkdir(exist_ok=False)
    rgb = inputs/'rgb'
    rgb.mkdir()
    model, current = baseline(args.locked, args.checkpoint, args.pose_model)
    transfer = torch.load(args.pose_model, weights_only=True, map_location='cpu')
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == 'train'}
    entries = load_index(args.train_index, sha256(args.locked), rows, 'train')
    roles = transfer['protocol']['roles']
    if set(roles) != set(entries) or sha256(args.train_index) != transfer['protocol']['train_index_sha256']:
        raise ValueError('Training requires the established fit and development split')

    def training(source, entry, arrays, metadata, records):
        archive_context(rgb, roles, source, entry, arrays, metadata, records)

    def test(source, entry, arrays, metadata, records):
        archive_context(rgb, {source['video_id']: 'external'}, source, entry, arrays, metadata, records)

    train = collect(model, rows, entries, roles, current['feature_contract'], step_s=STEP_S, attach_features=training)
    external, labels = evaluate(args, attach=test)
    if {context['group'] for context in train} & {context['group'] for context in external}:
        raise ValueError('External sources overlap fit/development source groups')
    manifest = dict(schema='c3_vjepa_contact_input_v1', checkpoint_sha256=sha256(args.checkpoint),
        locked_manifest_sha256=sha256(args.locked), train_index_sha256=sha256(args.train_index),
        annotation_sha256=sha256(args.annotations), baseline_threshold=current['thresholds'][0],
        published_contact_table_sha256=sha256(args.contact_table) if args.contact_table else None,
        redid_media_receipt_sha256=sha256(args.videos/'download.json'),
        external_labels=labels, contexts=[compact(row, rgb) for row in train+external])
    write_json(inputs/'benchmark.json', manifest)
    archive_path = args.out/'COLAB_FIRST_CONTACT_INPUTS.zip'
    with ZipFile(archive_path, 'x', compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for item in sorted(inputs.rglob('*')):
            if item.is_file():
                archive.write(item, 'inputs/'+item.relative_to(inputs).as_posix())
        for code in sorted(Path(__file__).parent.glob('*.py')):
            archive.write(code, 'src/'+code.name)
    print(f'Colab input and code bundle: {archive_path} ({archive_path.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument('--train-index', type=Path, default=Path('outputs/data_quality_v1/train_index.json'))
    torch.set_num_threads(4)
    export(parser.parse_args())
