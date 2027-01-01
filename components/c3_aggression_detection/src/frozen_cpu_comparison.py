"""Compare previously frozen CPU heads on a prospectively sampled control cohort.

No fitting, model selection or threshold search is performed by this module.
"""

import argparse
import json
from pathlib import Path

import torch

from src.compare_first_contact import replay
from src.cpu_early_fusion import features_for
from src.foundation_io import sha256, write_csv, write_json
from src.lock_splits import load_locked
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import current_scores, forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS


def validate_frozen_plan(plan, paths):
    expected = {Path(path).resolve(): digest for path, digest in plan['frozen_policies'].items()}
    actual = {path.resolve(): sha256(path) for path in paths}
    if not expected or actual != expected:
        raise ValueError('Policies must exactly match the hashes frozen before collection')


def validate_control_sources(contexts, labels, rows):
    for context in contexts:
        source = context['video_id']
        row = rows.get(source)
        if (row is None or row['split'] != 'val' or row['annotation_status'] != 'weak'
                or json.loads(row['intervals']) or source.startswith('f_')
                or row['leakage_group'] != context['group']
                or context['role'] != 'external_evaluation' or labels[source]['contact_s'] is not None):
            raise ValueError('Only weak publisher no-fight validation groups may enter this control replay')


def run(args):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    plan = json.loads(args.plan.read_text())
    validate_frozen_plan(plan, [args.baseline, *args.candidate])
    source_rows = {row['video_id']: row for row in load_locked(args.locked)}
    contexts = manifest['contexts']
    validate_control_sources(contexts, manifest['external_labels'], source_rows)
    if (receipt['input_manifest_sha256'] != sha256(args.manifest)
            or manifest['locked_manifest_sha256'] != sha256(args.locked)
            or manifest['checkpoint_sha256'] != sha256(args.baseline)
            or {c['video_id'] for c in contexts} != {r['source'] for r in plan['windows']}
            or len(contexts) != len(plan['windows'])
            or set(manifest['external_labels']) != {c['video_id'] for c in contexts}
            or any(c['video_id'] not in source_rows or source_rows[c['video_id']]['split'] != 'val'
                or source_rows[c['video_id']]['leakage_group'] != c['group']
                or c['role'] != 'external_evaluation'
                or manifest['external_labels'][c['video_id']]['contact_s'] is not None for c in contexts)):
        raise ValueError('Expected matching publisher no-fight validation contexts and split provenance')
    original = json.loads(args.training_manifest.read_text())
    original_groups = {c['group'] for c in original['contexts']}
    if original_groups & {c['group'] for c in contexts}:
        raise ValueError('Fresh sources overlap original fitting/development/diagnostic inputs')
    frozen_baseline = torch.load(args.baseline, map_location='cpu', weights_only=True)
    if float(frozen_baseline['thresholds'][0]) != manifest['baseline_threshold']:
        raise ValueError('Baseline threshold changed')
    args.out.mkdir(parents=True, exist_ok=False)
    labels = manifest['external_labels']
    baseline_report, baseline_rows = replay(contexts, current_scores(contexts), labels, manifest['baseline_threshold'])
    reports = {'current_stgcn': baseline_report}
    write_csv(args.out/'current_stgcn_scores.csv', baseline_rows)
    for path in args.candidate:
        frozen = torch.load(path, map_location='cpu', weights_only=True)
        if (frozen['schema'] not in ('c3_cpu_fusion_v1', 'c3_behave_transfer_v1')
                or any(frozen['encoding'][key] != receipt[key] for key in ENCODER_FIELDS)
                or frozen['encoding']['input_manifest_sha256'] != sha256(args.training_manifest)):
            raise ValueError('Frozen head has an incompatible feature or original source contract')
        pose = frozen.get('specification', {}).get('pose', frozen.get('mode') == 'pose_fusion')
        head = LinearReadout(frozen['state']['mean'].numel()).eval()
        head.load_state_dict(frozen['state'], strict=True)

        def loader(context, directory, provenance):
            return features_for(context, directory, provenance, pose=pose)

        scores = forecasts(contexts, head, args.features, receipt, feature_loader=loader)
        report, timeline = replay(contexts, scores, labels, frozen['threshold'])
        name = path.parent.name
        if name in reports:
            raise ValueError('Candidate output names must be unique')
        reports[name] = report
        write_csv(args.out/f'{name}_scores.csv', timeline)
    coverage = {}
    for name, report in reports.items():
        decisions = sum(row['decisions'] for row in report['sources'])
        covered = sum(row['covered'] for row in report['sources'])
        coverage[name] = dict(decisions=decisions, usable_scores=covered,
            usable_score_fraction=covered/decisions if decisions else None)
    write_json(args.out/'comparison.json', dict(reports=reports, score_coverage=coverage,
        frozen_plan_sha256=sha256(args.plan), input_sha256=sha256(args.manifest),
        encoder_receipt_sha256=sha256(args.features/'encoding.json'),
        test_sources_used=0, models_trained=0, thresholds_changed=False,
        label_status='Weak publisher no-fight controls; no independently verified scene labels',
        scope='Fresh relative to enumerated exclusion histories; negative-only evaluation supplies no new recall estimate'))
    for name, result in reports.items():
        print(name, {key: value for key, value in result.items() if key != 'sources'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'features', 'plan', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('weights/baseline_weak_onset_guarded_v1.pt'))
    parser.add_argument('--candidate', type=Path, action='append', required=True)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--training-manifest', type=Path,
        default=Path('outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json'))
    torch.set_num_threads(2)
    run(parser.parse_args())
