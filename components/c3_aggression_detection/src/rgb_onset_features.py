"""Frozen Torchvision video features from timestamped prefixes."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.video import MC3_18_Weights, mc3_18

from src.foundation_io import json_text, sha256, write_json


CLIP_FRAMES = 8
SAMPLE_FPS = 8
RGB_DIM = 512
CHECKPOINT_HASH_PREFIX = 'a90a0ba3'


def clip_frame_indices(cutoff_frame, first_frame, fps):
    offsets = np.ceil(np.arange(CLIP_FRAMES-1, -1, -1)*fps/SAMPLE_FPS-1e-9).astype(np.int64)
    indices = cutoff_frame-offsets
    return indices if indices[0] >= first_frame and np.all(np.diff(indices) > 0) else None


def clip_plan(arrays, metadata, records):
    starts = {}
    for segment, index in zip(arrays['segment_id'], arrays['frame_index'], strict=True):
        starts.setdefault(int(segment), int(index))
    return [clip_frame_indices(row['source_frame_number'], starts[row['segment_id']], metadata['source_fps'])
        for row in records]


def decode_rgb(path, indices, metadata):
    if not indices:
        return {}
    capture = cv2.VideoCapture(str(path))
    try:
        if (not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != metadata['source_frames']
                or abs(capture.get(cv2.CAP_PROP_FPS)-metadata['source_fps']) > 1e-4):
            raise ValueError(f'RGB source decode does not match the pose timeline: {path}')
        first = min(indices)
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames = {}
        for index in range(first, max(indices)+1):
            if index not in indices:
                if not capture.grab():
                    raise ValueError(f'Cannot advance to source frame {index}: {path}')
                continue
            success, frame = capture.read()
            if not success:
                raise ValueError(f'Cannot decode source frame {index}: {path}')
            resized = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_LINEAR)
            frames[index] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        return frames
    finally:
        capture.release()


class FrozenVideoFeatures:
    def __init__(self, weights, device, cache_directory):
        self.weights_sha256 = sha256(weights)
        if not self.weights_sha256.startswith(CHECKPOINT_HASH_PREFIX):
            raise ValueError('Expected the official Torchvision MC3-18 Kinetics-400 checkpoint')
        self.device = torch.device(device)
        self.model = mc3_18(weights=None)
        self.model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'), strict=True)
        self.model.fc = nn.Identity()
        self.model.to(self.device).eval().requires_grad_(False)
        self.processor = MC3_18_Weights.KINETICS400_V1.transforms()
        self.directory = Path(cache_directory)
        self.directory.mkdir(exist_ok=True, parents=True)

    @torch.inference_mode()
    def __call__(self, source, entry, arrays, metadata, records, allowed=None):
        plan = clip_plan(arrays, metadata, records)
        eligible = [index for index, clip in enumerate(plan) if clip is not None and (allowed is None or index in allowed)]
        used_plans = [plan[index].tolist() for index in eligible]
        contract = dict(source_sha256=source['content_sha256'], pose_cache_sha256=entry['cache_sha256'],
            weights_sha256=self.weights_sha256, clip_frame_indices=used_plans, eligible=eligible,
            implementation_sha256=sha256(__file__), torch_version=str(torch.__version__), device=str(self.device))
        name = source['video_id']
        features_path = self.directory/(name+'.npy')
        metadata_path = self.directory/(name+'.json')
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text(encoding='utf-8'))
            if previous['contract'] != contract or sha256(features_path) != previous['features_sha256']:
                raise ValueError(f'RGB feature cache differs from this experiment: {name}')
            features = np.load(features_path, allow_pickle=False)
        else:
            if sha256(source['video']) != source['content_sha256']:
                raise ValueError(f'Original recording changed: {name}')
            frames = decode_rgb(source['video'], {frame for clip in used_plans for frame in clip}, metadata)
            batches = []
            batch_size = 8 if self.device.type == 'cuda' else 4
            for start in range(0, len(used_plans), batch_size):
                clips = used_plans[start:start+batch_size]
                tensor = torch.from_numpy(np.stack([[frames[index] for index in clip] for clip in clips]))
                batches.append(self.model(self.processor(tensor.to(self.device))).cpu().numpy())
            features = np.concatenate(batches) if batches else np.zeros((0, RGB_DIM), np.float32)
            if not np.isfinite(features).all():
                raise ValueError(f'Nonfinite RGB features: {name}')
            with features_path.open('xb') as stream:
                np.save(stream, features, allow_pickle=False)
            write_json(metadata_path, dict(contract=contract, features_sha256=sha256(features_path)))
        if features.shape != (len(eligible), RGB_DIM) or not np.isfinite(features).all():
            raise ValueError(f'Invalid RGB feature shape or values: {name}')
        for index, feature in zip(eligible, features, strict=True):
            records[index]['rgb'] = feature
