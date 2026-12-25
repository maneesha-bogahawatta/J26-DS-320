"""Predeclared fitting-only temporal pairwise loss ablation using cached CPU features."""

import argparse
import json
from pathlib import Path

import torch

from src.cpu_early_fusion import run
from src.cpu_early_fusion import features_for
from src.compare_first_contact import replay
from src.foundation_io import sha256, write_csv, write_json
from src.frozen_cpu_comparison import validate_control_sources
from src.lock_splits import load_locked
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import current_scores, forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS


EXPERIMENTS = {
    'mean_ranking_control': dict(pose=False,
        training=dict(hard_negative_strength=3., rank_weight=.1, penalty=.3)),
    'temporal_pairs_01': dict(pose=False,
        training=dict(hard_negative_strength=3., rank_weight=.1, penalty=.3,
            pairwise_ranking=True, rank_margin=.5)),
    'temporal_pairs_03': dict(pose=False,
        training=dict(hard_negative_strength=3., rank_weight=.3, penalty=.3,
            pairwise_ranking=True, rank_margin=.5)),
}


def diagnose_trials(args):
    original = json.loads(args.manifest.read_text())
    reference_receipt = json.loads((args.features/'encoding.json').read_text())
    original_contexts = [c for c in original['contexts'] if c['role'] == 'external_evaluation']
    excluded = {c['group'] for c in original['contexts'] if c['role'] in ('fit', 'dev')}
    rows = {row['video_id']: row for row in load_locked(args.locked)}
    cohorts = [('redid_and_short_controls', original_contexts, original['external_labels'],
        args.features, reference_receipt)]
    for name, path, directory in (
        ('long_controls', args.control_manifest, args.control_features),
        ('later_controls', args.extra_control_manifest, args.extra_control_features)):
        payload = json.loads(path.read_text())
        receipt = json.loads((directory/'encoding.json').read_text())
        if (payload['locked_manifest_sha256'] != sha256(args.locked)
                or receipt['input_manifest_sha256'] != sha256(path)
                or any(receipt[key] != reference_receipt[key] for key in ENCODER_FIELDS)
                or excluded & {c['group'] for c in payload['contexts']}):
            raise ValueError('Diagnostic inputs must be authenticated and separate from fitting/development')
        validate_control_sources(payload['contexts'], payload['external_labels'], rows)
        cohorts.append((name, payload['contexts'], payload['external_labels'], directory, receipt))
    destination = getattr(args, 'diagnostics_out', None) or args.out
    if destination != args.out:
        destination.mkdir(parents=True, exist_ok=False)
    diagnostics = {}
    for name, contexts, labels, directory, receipt in cohorts:
        reports = {}
        reports['current_stgcn'], _ = replay(contexts, current_scores(contexts), labels, original['baseline_threshold'])
        for trial in EXPERIMENTS:
            frozen = torch.load(args.out/'trials'/f'{trial}.pt', map_location='cpu', weights_only=True)
            head = LinearReadout(frozen['state']['mean'].numel()).eval()
            head.load_state_dict(frozen['state'], strict=True)

            def loader(context, cache, provenance):
                return features_for(context, cache, provenance, pose=False)

            report, timeline = replay(contexts, forecasts(contexts, head, directory, receipt,
                feature_loader=loader), labels, frozen['threshold'])
            reports[trial] = report
            write_csv(destination/f'{name}_{trial}_scores.csv', timeline)
        diagnostics[name] = reports
        print(name, {trial: dict(hits=r['contact_hits'], controls=r['negative_false_alarms'],
            off_window=r['off_window_warnings']) for trial, r in reports.items()}, flush=True)
    write_json(destination/'trial_diagnostics.json', dict(diagnostics=diagnostics,
        interpretation='Previously inspected diagnostic cohorts; all thresholds frozen on UBI development; no external model selection',
        default_checkpoint_changed=False, test_sources_used=0))


def execute(args):
    if getattr(args, 'diagnose_only', False):
        diagnose_trials(args)
        return
    write_json(args.out.with_suffix('.plan.json'), dict(experiments=EXPERIMENTS,
        selection='Existing source-separated UBI development only; prior alarm budgets and tie rules unchanged',
        input_manifest_sha256=sha256(args.manifest), encoder_receipt_sha256=sha256(args.features/'encoding.json'),
        all_frozen_trials_replayed=True, diagnostics_used_for_selection=False,
        test_sources_used=0, interpretation='Publisher weak onset proxies; no verified threatening cues added'))
    args.save_trials = True
    run(args, experiments=EXPERIMENTS)
    diagnose_trials(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'features', 'control-manifest', 'control-features',
            'extra-control-manifest', 'extra-control-features', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--diagnose-only', action='store_true', help='Replay saved heads without fitting or threshold selection')
    parser.add_argument('--diagnostics-out', type=Path, help='Fresh directory for replay reports; saved heads stay under --out')
    args = parser.parse_args()
    torch.set_num_threads(2)
    execute(args)
