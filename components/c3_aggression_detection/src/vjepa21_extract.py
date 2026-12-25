"""Standalone extractor for the official V-JEPA 2.1 ViT-B/16 release."""

import argparse
from contextlib import nullcontext
from hashlib import file_digest, sha256 as hash_bytes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch


META_REV = '204698b45b3712590f06245fbfba32d3be539812'
CPU_CONVERSION_SHA256 = '60de5fc3e6bdcb026b00c7e5d4c0f485f634dc42bb2397296ec45341a62de7e8'


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_encoder(repo, weights, device, crop_size):
    if subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() != META_REV:
        raise ValueError('Expected the pinned official Meta release')
    # This file must run by path in its own process. The upstream checkout
    # and the Component 03 repository both use a package named `src`.
    component_root = Path(__file__).resolve().parents[1]
    # Embedded Windows Python ignores PYTHONPATH when using python311._pth.
    deps = component_root/'outputs/first_contact_full_v1/vjepa_deps'
    if sys.flags.isolated and repo.resolve() == deps.parent/'meta_vjepa2' and deps.is_dir():
        sys.path.insert(0, str(deps))
    sys.path[:] = [entry for entry in sys.path if Path(entry or '.').resolve() != component_root]
    sys.path.insert(0, str(repo.resolve()))
    from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_base_384
    from evals.hub.preprocessor import vjepa2_preprocessor

    model, predictor = vjepa2_1_vit_base_384(pretrained=False)
    del predictor
    if weights.suffix == '.safetensors':
        if device != 'cpu' or sha256(weights) != CPU_CONVERSION_SHA256:
            raise ValueError('The encoder-only conversion is pinned for the local CPU experiment')
        from safetensors.torch import load_file

        state = load_file(str(weights), device='cpu')
    else:
        state = torch.load(weights, weights_only=True, map_location='cpu', mmap=True)['ema_encoder']
    model.load_state_dict(_clean_backbone_key(state), strict=True)
    return model.to(device).eval().requires_grad_(False), vjepa2_preprocessor(crop_size=crop_size)


def decode_frame(raw, offsets, index):
    bgr = cv2.imdecode(raw[offsets[index]:offsets[index+1]], cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Corrupt prepared image')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def encode(model, processor, path, batch_size, device, selected=None):
    with np.load(path, allow_pickle=False) as data:
        raw, offsets, windows, indices = (data[k] for k in ('jpeg', 'offsets', 'clip_frames', 'decision_indices'))
    if len(windows) != len(indices) or windows.shape != (len(indices), 8):
        raise ValueError('Unexpected eight-frame cutoff matrix')
    if selected is not None:
        windows, indices = windows[selected], indices[selected]
    if not len(indices):
        return indices, np.empty((0, model.embed_dim), np.float32)
    batches = []
    # The evaluation transforms act independently on each frame. Bound memory
    # on continuous recordings while preserving frame order and model batches.
    chunk_size = 16 * batch_size
    for first in range(0, len(windows), chunk_size):
        chunk = windows[first:first+chunk_size]
        frames, positions = np.unique(chunk, return_inverse=True)
        local_windows = positions.reshape(chunk.shape)
        images = np.stack([decode_frame(raw, offsets, frame) for frame in frames])
        transformed = processor(images)[0].permute(1, 0, 2, 3)
        for start in range(0, len(chunk), batch_size):
            batch = transformed[local_windows[start:start+batch_size]].permute(0, 2, 1, 3, 4).contiguous().to(device)
            precision = torch.autocast('cuda', dtype=torch.float16) if device == 'cuda' else nullcontext()
            with precision:
                tokens = model(batch)
            batches.append(tokens.float().mean(dim=1).cpu().numpy())
    features = np.concatenate(batches)
    if not np.isfinite(features).all():
        raise ValueError('V-JEPA returned nonfinite features')
    return indices, features


def window_hashes(path):
    with np.load(path, allow_pickle=False) as data:
        raw, offsets, windows, indices = (data[k] for k in ('jpeg', 'offsets', 'clip_frames', 'decision_indices'))
    hashes = [hash_bytes(raw[offsets[i]:offsets[i+1]].tobytes()).digest() for i in range(len(offsets)-1)]
    return indices, [hash_bytes(b''.join(hashes[int(i)] for i in window)).digest() for window in windows]


def matched_windows(new_path, old_path, old_indices):
    new_indices, new_hashes = window_hashes(new_path)
    previous_indices, previous_hashes = window_hashes(old_path)
    if not np.array_equal(previous_indices, old_indices):
        raise ValueError('Reusable feature positions differ from the authenticated old image windows')
    old = {int(index): (position, fingerprint) for position, (index, fingerprint)
        in enumerate(zip(previous_indices, previous_hashes, strict=True))}
    return new_indices, {position: old[int(index)][0] for position, (index, fingerprint)
        in enumerate(zip(new_indices, new_hashes, strict=True))
        if int(index) in old and old[int(index)][1] == fingerprint}


def main(args):
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a Colab GPU runtime before running the official encoder')
    payload = args.inputs/'benchmark.json'
    manifest = json.loads(payload.read_text())
    if manifest['schema'] != 'c3_vjepa_contact_input_v1':
        raise ValueError('Expected the Component 03 causal windows bundle')
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    configuration = dict(model='V-JEPA 2.1 ViT-B/16', upstream_rev=META_REV, weights_sha256=sha256(args.weights),
        device=args.device, crop_size=args.crop_size, torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
        checkpoint_format='third_party_encoder_fp16' if args.weights.suffix == '.safetensors' else 'official_meta_release',
        algorithm='8 causal RGB frames at 8fps, center crop, mean pool; CUDA fp16 or CPU fp32')
    reuse = json.loads((args.reuse/'encoding.json').read_text()) if args.reuse else {}
    if reuse and any(reuse.get(key) != value for key, value in configuration.items()):
        raise ValueError('Embeddings from a different encoder, device or preprocessing cannot be reused')
    if args.reuse_inputs and (not reuse or sha256(args.reuse_inputs/'benchmark.json') != reuse['input_manifest_sha256']):
        raise ValueError('Partial reuse requires the exact original input bundle')
    model, processor = load_encoder(args.repo, args.weights, args.device, args.crop_size)
    features = {}
    inputs_hashes = {}
    reused_decisions = {}
    for context in manifest['contexts']:
        key = context['video_id']
        image_path = args.inputs/'rgb'/f'{key}.npz'
        if sha256(image_path) != context['rgb_sha256']:
            raise ValueError(f'Prepared image windows changed: {key}')
        dest = args.out/f'{key}.npz'
        inputs_hashes[key] = context['rgb_sha256']
        if reuse.get('rgb_sha256', {}).get(key) == context['rgb_sha256']:
            old = args.reuse/f'{key}.npz'
            if sha256(old) != reuse['embeddings_sha256'][key]:
                raise ValueError(f'Reusable embeddings changed: {key}')
            shutil.copyfile(old, dest)
            print(f'{key}: reused exact-input embeddings', flush=True)
        elif args.reuse_inputs and key in reuse.get('embeddings_sha256', {}):
            old = args.reuse/f'{key}.npz'
            old_rgb = args.reuse_inputs/'rgb'/f'{key}.npz'
            if sha256(old) != reuse['embeddings_sha256'][key] or sha256(old_rgb) != reuse['rgb_sha256'][key]:
                raise ValueError('Original partial-reuse feature or image archive changed')
            with np.load(old, allow_pickle=False) as data:
                old_indices, old_matrix = data['indices'], data['embeddings']
            indices, matching = matched_windows(image_path, old_rgb, old_indices)
            missing = [i for i in range(len(indices)) if i not in matching]
            _, fresh = encode(model, processor, image_path, args.batch_size, args.device,
                selected=np.asarray(missing, np.int64))
            matrix = np.empty((len(indices), old_matrix.shape[1]), np.float32)
            if matching:
                matrix[list(matching)] = old_matrix[list(matching.values())]
            matrix[missing] = fresh
            if not np.isfinite(matrix).all():
                raise ValueError('Nonfinite partial-reuse output')
            with dest.open('xb') as stream:
                np.savez(stream, indices=indices, embeddings=matrix)
            reused_decisions[key] = len(matching)
            print(f'{key}: {len(missing)} new / {len(matching)} exact-window reused embeddings', flush=True)
        else:
            indices, matrix = encode(model, processor, image_path, args.batch_size, args.device)
            with dest.open('xb') as stream:
                np.savez(stream, indices=indices, embeddings=matrix)
            print(f'{key}: {len(indices)} {args.device} embeddings', flush=True)
        features[key] = sha256(dest)
    receipt = dict(configuration, input_manifest_sha256=sha256(payload), embeddings_sha256=features,
        rgb_sha256=inputs_hashes, elapsed_s=round(time.monotonic()-started, 2))
    if args.reuse_inputs:
        receipt.update(reused_decisions=reused_decisions, reuse_receipt_sha256=sha256(args.reuse/'encoding.json'))
    (args.out/'encoding.json').write_text(json.dumps(receipt, sort_keys=True, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, choices=range(1, 9), default=2, metavar='1..8')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--crop-size', type=int, choices=(128, 384), default=384)
    parser.add_argument('--reuse', type=Path)
    parser.add_argument('--reuse-inputs', type=Path)
    torch.set_num_threads(4)
    main(parser.parse_args())
