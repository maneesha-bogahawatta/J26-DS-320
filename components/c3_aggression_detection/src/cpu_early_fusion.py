"""Train CPU probes with explicit masks for unavailable past and pose evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.compare_first_contact import replay
from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked
from src.vjepa_contact_probe import choose_threshold, current_scores, fitted_head, forecasts, load_features
from src.vjepa_temporal_probe import causal_pairs


def features_for(context, directory, receipt, *, pose):
    indices, recent = load_features(context, directory, receipt)
    current, previous, gaps = causal_pairs(context['records'], indices)
    change = np.zeros_like(recent)
    history = np.zeros((len(indices), 1), np.float32)
    change[current] = (recent[current]-recent[previous])/gaps[:, None]
    history[current] = 1.
    parts = [recent, change, history]
    if pose:
        available = np.array([context['records'][i]['score'] is not None for i in indices], np.float32)
        scores = np.array([context['records'][i]['score'] or 0. for i in indices], np.float32)
        delta = np.zeros(len(indices), np.float32)
        paired = available[current]*available[previous]
        delta[current] = (scores[current]-scores[previous])/gaps*paired
        pair_mask = np.zeros(len(indices), np.float32)
        pair_mask[current] = paired
        parts.append(np.stack((scores, available, delta, pair_mask), axis=1))
    return indices, np.concatenate(parts, axis=1)


def run(args, *, experiments=None):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    if (manifest['schema'] != 'c3_vjepa_contact_input_v1'
            or receipt['input_manifest_sha256'] != sha256(args.manifest)
            or manifest['locked_manifest_sha256'] != sha256(args.locked)):
        raise ValueError('The embedding cache and source-locked manifest must match')
    roles = {role: [c for c in manifest['contexts'] if c['role'] == role]
        for role in ('fit', 'dev', 'external_evaluation')}
    locked = {r['video_id']: r for r in load_locked(args.locked) if r['split'] == 'train'}
    fit, dev = roles['fit'], roles['dev']
    if (not fit or not dev or {c['group'] for c in fit} & {c['group'] for c in dev}
            or any(c['video_id'] not in locked or locked[c['video_id']]['leakage_group'] != c['group'] for c in fit+dev)):
        raise ValueError('Fitting and development must use separate locked training source groups')
    args.out.mkdir(parents=True, exist_ok=False)
    experiments = experiments or {'history_mask': dict(pose=False, training={}),
        'pose_fusion': dict(pose=True, training={})}
    models, development = {}, {}
    for mode, specification in experiments.items():
        def loader(context, directory, provenance):
            return features_for(context, directory, provenance, pose=specification['pose'])

        head, counts = fitted_head(fit, args.features, receipt, feature_loader=loader,
            **specification['training'])
        threshold, reference, selected = choose_threshold(dev,
            forecasts(dev, head, args.features, receipt, feature_loader=loader), manifest['baseline_threshold'])
        models[mode] = (head, threshold)
        development[mode] = dict(counts=counts, threshold=threshold, results=selected,
            specification=specification)
        if getattr(args, 'save_trials', False):
            trials = args.out/'trials'
            trials.mkdir(exist_ok=True)
            with (trials/f'{mode}.pt').open('xb') as stream:
                torch.save(dict(schema='c3_cpu_fusion_v1', mode=mode, threshold=threshold,
                    state=head.state_dict(), input_sha256=sha256(args.manifest), encoding=receipt,
                    specification=specification), stream)
        print('development', mode, 'hits', selected['contact_hits'], 'false alarms',
            selected['negative_false_alarms'], 'off-window', selected['off_window_warnings'], flush=True)
    # Select solely on development events, then freeze before any diagnostic replay.
    choice = max(development, key=lambda name: (development[name]['results']['contact_hits'],
        -development[name]['results']['negative_false_alarms'], -development[name]['results']['off_window_warnings']))
    head, threshold = models[choice]
    with (args.out/'candidate.pt').open('xb') as stream:
        torch.save(dict(schema='c3_cpu_fusion_v1', mode=choice, threshold=threshold, state=head.state_dict(),
            input_sha256=sha256(args.manifest), encoding=receipt,
            specification=experiments[choice]), stream)
    write_json(args.out/'development.json', dict(selected=choice, trials=development, baseline=reference))
    def selected_loader(context, directory, provenance):
        return features_for(context, directory, provenance, pose=experiments[choice]['pose'])

    diagnostics = {}
    for name, contexts, labels, directory, provenance in [
        ('redid', roles['external_evaluation'], manifest['external_labels'], args.features, receipt)]:
        candidate, _ = replay(contexts, forecasts(contexts, head, directory, provenance,
            feature_loader=selected_loader), labels, threshold)
        baseline, _ = replay(contexts, current_scores(contexts), labels, manifest['baseline_threshold'])
        diagnostics[name] = dict(candidate=candidate, current_stgcn=baseline)
    other = json.loads(args.control_manifest.read_text())
    other_receipt = json.loads((args.control_features/'encoding.json').read_text())
    if (sha256(args.control_manifest) != other_receipt['input_manifest_sha256']
            or any(other_receipt[k] != receipt[k] for k in ('model', 'weights_sha256', 'crop_size', 'device', 'algorithm'))
            or {c['group'] for c in other['contexts']} & {c['group'] for c in fit+dev}):
        raise ValueError('Control recordings must be separate groups with matching encoder provenance')
    controls, labels = other['contexts'], other['external_labels']
    candidate, _ = replay(controls, forecasts(controls, head, args.control_features, other_receipt,
        feature_loader=selected_loader), labels, threshold)
    reference, _ = replay(controls, current_scores(controls), labels, manifest['baseline_threshold'])
    diagnostics['long_controls'] = dict(candidate=candidate, current_stgcn=reference)
    write_json(args.out/'comparison.json', dict(selected=choice, diagnostics=diagnostics,
        evaluation='Repeated diagnostic datasets; model and threshold selected on source-separated UBI development only',
        locked_test_sources_used=0))
    for name, results in diagnostics.items():
        print(name, {key: value for key, value in results['candidate'].items() if key != 'sources'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--control-manifest', type=Path, required=True)
    parser.add_argument('--control-features', type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
