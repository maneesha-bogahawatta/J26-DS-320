"""Replay a frozen temporal policy on source-separated contact or no-fight data."""

import argparse
import json
from pathlib import Path

import torch

from src.compare_first_contact import replay
from src.foundation_io import sha256, write_csv, write_json
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import current_scores, forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS, REFERENCE_MAX_S, REFERENCE_MIN_S, REFERENCE_PREFERRED_S, table_for


def compare(args):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    frozen = torch.load(args.policy, map_location='cpu', weights_only=True)
    if (frozen['schema'] != 'c3_temporal_frozen_v1' or frozen['mode'] != 'recent_plus_change'
            or frozen['lag_s'] != [REFERENCE_MIN_S, REFERENCE_PREFERRED_S, REFERENCE_MAX_S]
            or manifest['schema'] != 'c3_vjepa_contact_input_v1'
            or frozen['locked_manifest_sha256'] != manifest['locked_manifest_sha256']
            or frozen['encoder'] != {key: receipt[key] for key in ENCODER_FIELDS}
            or sha256(args.manifest) != receipt['input_manifest_sha256']):
        raise ValueError('The external cache and the frozen policy differ in provenance or feature contract')
    contexts = [row for row in manifest['contexts'] if row['role'] == 'external_evaluation']
    labels = manifest['external_labels']
    if (len(contexts) != len(labels) or set(labels) != {row['video_id'] for row in contexts}
            or {row['group'] for row in contexts} & set(frozen['development_groups'])):
        raise ValueError('External evaluation must match its receipt and exclude fitting/development sources')
    head = LinearReadout(frozen['state']['mean'].numel()).eval()
    head.load_state_dict(frozen['state'], strict=True)

    def paired_features(context, directory, provenance):
        indices, features = table_for(context, directory, provenance)
        return indices, features[frozen['mode']]

    current, current_rows = replay(contexts, current_scores(contexts), labels, manifest['baseline_threshold'])
    scores = forecasts(contexts, head, args.features, receipt, feature_loader=paired_features)
    candidate, candidate_rows = replay(contexts, scores, labels, frozen['threshold'])
    args.out.mkdir(parents=True, exist_ok=False)
    for name, result, timeline in (('current_stgcn', current, current_rows), ('temporal_vjepa', candidate, candidate_rows)):
        write_csv(args.out/f'{name}_scores.csv', timeline)
        print(name, {key: value for key,value in result.items() if key != 'sources'}, flush=True)
    write_json(args.out/'comparison.json', dict(current_stgcn=current, temporal_vjepa=candidate,
        policy_sha256=sha256(args.policy), source_manifest_sha256=sha256(args.manifest),
        encoding_sha256=sha256(args.features/'encoding.json'), evaluation_kind=manifest.get('external_protocol',
            'Previously observed Re-DID and short UBI controls; paired replay without external fitting or tuning'),
        test_sources_used=False, thresholds_updated=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    compare(parser.parse_args())
