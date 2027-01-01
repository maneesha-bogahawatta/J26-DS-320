"""Run saved recurrent AI checkpoints on existing authenticated causal feature caches."""

import argparse
import json
from pathlib import Path

import torch

from src.compare_first_contact import replay
from src.foundation_io import sha256, write_csv, write_json
from src.lock_splits import load_locked
from src.train_causal_gru import load_ensemble, probabilities, tables
from src.vjepa_temporal_probe import ENCODER_FIELDS


def run(args):
    frozen, models = load_ensemble(args.model)
    receipt = json.loads((args.features/'encoding.json').read_text())
    payload = json.loads(args.manifest.read_text())
    if (receipt['input_manifest_sha256'] != sha256(args.manifest)
            or payload['locked_manifest_sha256'] != sha256(args.locked)
            or any(receipt[k] != frozen['encoder'][k] for k in ENCODER_FIELDS)):
        raise ValueError('Checkpoint/source/encoder provenance does not match')
    contexts = [c for c in payload['contexts'] if c['role'] == 'external_evaluation']
    protected = {r['video_id'] for r in load_locked(args.locked) if r['split'] == 'test'}
    if not contexts or set(payload['external_labels']) != {c['video_id'] for c in contexts} or protected & {c['video_id'] for c in contexts}:
        raise ValueError('Use the existing external diagnostics; locked test sources are excluded')
    data = tables(contexts, args.features, receipt, frozen['projection'])
    scores = probabilities(data, models, linear=frozen['variant'] == 'matched_linear')
    report, timeline = replay(contexts, scores, payload['external_labels'], frozen['threshold'])
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'results.json', dict(model_sha256=sha256(args.model), model_variant=frozen['variant'],
        results=report, causal_inference=True, future_targets_read=False, parameters_updated=False))
    write_csv(args.out/'scores.csv', timeline)
    print({k: v for k, v in report.items() if k != 'sources'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'manifest', 'features', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    torch.set_num_threads(2)
    run(parser.parse_args())
