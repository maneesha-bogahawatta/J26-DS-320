"""Matched dense-data linear/GRU/future-latent pilot, with development-only selection."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.causal_latent_gru import CausalLatentGRU, fit_projection, future_targets, histories, project, truncate_history
from src.compare_first_contact import replay
from src.early_onset_experiment import fit_readout
from src.foundation_io import sha256, write_csv, write_json
from src.frozen_cpu_comparison import validate_control_sources
from src.lock_splits import load_locked
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import choose_threshold, current_scores, load_features
from src.vjepa_temporal_probe import ENCODER_FIELDS


SEEDS = (7, 19, 43)


def load_ensemble(path):
    frozen = torch.load(path, map_location='cpu', weights_only=True)
    if frozen['schema'] != 'c3_causal_gru_v1' or frozen['plan_sha256'] != sha256(path.parent/'plan.json'):
        raise ValueError('Recurrent checkpoint and frozen training plan differ')
    projection = frozen['projection']
    dimensions = projection['mean'].numel() if projection['basis'] is None else projection['basis'].shape[1]
    models = []
    for state in frozen['states']:
        model = LinearReadout(dimensions) if frozen['variant'] == 'matched_linear' else CausalLatentGRU(dimensions=dimensions)
        model.load_state_dict(state, strict=True)
        models.append(model.eval())
    return frozen, models


def tables(contexts, directory, receipt, projection, *, training=False):
    result = []
    for context in contexts:
        indices, values = load_features(context, directory, receipt)
        latent = project(values, projection)
        x, lengths = histories(context['records'], indices, latent)
        if training:
            future, mask = future_targets(context['records'], indices, latent)
        else:
            future, mask = np.zeros_like(latent), np.zeros(len(indices), bool)
        result.append(dict(context=context, indices=indices, latent=latent, x=x, lengths=lengths,
            future=future, future_mask=mask))
    return result


def fitting_arrays(data):
    x = torch.from_numpy(np.concatenate([t['x'] for t in data]))
    lengths = torch.from_numpy(np.concatenate([t['lengths'] for t in data]))
    future = torch.from_numpy(np.concatenate([t['future'] for t in data]))
    future_mask = torch.from_numpy(np.concatenate([t['future_mask'] for t in data]))
    groups, targets = [], []
    for table in data:
        c = table['context']
        for index in table['indices']:
            groups.append(c['group'])
            label = c['records'][int(index)]['train_target']
            targets.append(float(label) if label in (0, 1) else -1.)
    strata = Counter((group, label) for group, label in zip(groups, targets) if label >= 0)
    class_groups = Counter(label for _, label in strata)
    if set(class_groups) != {0., 1.}:
        raise ValueError('Dense training requires both weak classes')
    weights = torch.tensor([.5/(strata[group, label]*class_groups[label]) if label >= 0 else 0.
        for group, label in zip(groups, targets)])
    future_counts = Counter(group for group, valid in zip(groups, future_mask) if valid)
    future_weights = torch.tensor([1./(len(future_counts)*future_counts[group]) if valid else 0.
        for group, valid in zip(groups, future_mask)])
    return x, lengths, torch.tensor(targets), weights, future, future_weights


@torch.inference_mode()
def probabilities(data, models, *, linear=False):
    result = []
    for t in data:
        if linear:
            probability = models[0](torch.from_numpy(t['latent'])).sigmoid()
        else:
            x, lengths = torch.from_numpy(t['x']), torch.from_numpy(t['lengths'])
            probability = torch.stack([model(x, lengths)[0].sigmoid() for model in models]).mean(0)
        values = [None]*len(t['context']['records'])
        for i, p in zip(t['indices'], probability.tolist(), strict=True):
            values[int(i)] = p
        result.append(values)
    return result


def run(args):
    dense_path = args.inputs/'benchmark.json'
    dense, original = (json.loads(path.read_text()) for path in (dense_path, args.original))
    receipt = json.loads((args.features/'encoding.json').read_text())
    original_receipt = json.loads((args.original_features/'encoding.json').read_text())
    if (receipt['input_manifest_sha256'] != sha256(dense_path)
            or original_receipt['input_manifest_sha256'] != sha256(args.original)
            or any(receipt[k] != original_receipt[k] for k in ENCODER_FIELDS)
            or dense['locked_manifest_sha256'] != sha256(args.locked)
            or dense['dense_plan_sha256'] != sha256(args.inputs/'plan.json')
            or json.loads((args.inputs/'plan.json').read_text())['original_input_sha256'] != sha256(args.original)):
        raise ValueError('Dense/original source provenance differs')
    all_rows = {r['video_id']: r for r in load_locked(args.locked)}
    rows = {key: r for key, r in all_rows.items() if r['split'] == 'train'}
    original_fit = {c['video_id']: c for c in original['contexts'] if c['role'] == 'fit'}
    fit = dense['contexts']
    dev = [c for c in original['contexts'] if c['role'] == 'dev']
    if (any(c['role'] != 'fit' or c['video_id'] not in original_fit or c['video_id'] not in rows
            or rows[c['video_id']]['leakage_group'] != c['group']
            or c['records'] != original_fit[c['video_id']]['records'] for c in fit)
            or any(c['video_id'] not in rows or rows[c['video_id']]['leakage_group'] != c['group'] for c in dev)
            or {c['group'] for c in fit} & {c['group'] for c in dev}):
        raise ValueError('Recurrent fitting and development must remain separate original training groups')
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'plan.json', dict(architecture=f'{args.representation} representation; 32-unit causal GRU; 0.8s future-latent target',
        history_s=4., max_steps=11, seeds=list(SEEDS), epochs=args.epochs,
        variants=dict(matched_linear=None, causal_gru=0., causal_gru_future=.1),
        learning_rate=.003, weight_decay=.01, history_truncation='Uniform random retained suffix, independent of label',
        input_sha256=sha256(dense_path), original_sha256=sha256(args.original),
        selection='Existing UBI development only; fixed epochs and mean ensemble over all three seeds',
        label_status='Weak publisher-onset proxy, not verified threatening cues', test_sources_used=0))
    values = np.concatenate([load_features(c, args.features, receipt)[1] for c in fit])
    projection = fit_projection(values, dimensions=32 if args.representation == 'pca' else None)
    train_data = tables(fit, args.features, receipt, projection, training=True)
    dev_data = tables(dev, args.original_features, original_receipt, projection)
    x, lengths, targets, weights, future, future_weights = fitting_arrays(train_data)
    labelled = weights > 0
    latent = torch.from_numpy(np.concatenate([t['latent'] for t in train_data]))
    control = LinearReadout(latent.shape[1]).eval()
    control.mean.copy_(latent[labelled].mean(0))
    control.scale.copy_(latent[labelled].std(0, correction=0).clamp_min(.01))
    fit_readout(control, latent[labelled], targets[labelled], weights[labelled], [], penalty=.3, rank_weight=0.)
    ensembles = {'matched_linear': [control]}
    for name, auxiliary in (('causal_gru', 0.), ('causal_gru_future', .1)):
        models = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = CausalLatentGRU(dimensions=latent.shape[1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
            for epoch in range(args.epochs):
                model.train()
                partial_x, partial_lengths = truncate_history(x, lengths, generator)
                logits, predicted = model(partial_x, partial_lengths)
                loss = (F.binary_cross_entropy_with_logits(logits, targets.clamp_min(0), reduction='none')*weights).sum()
                loss = loss + auxiliary*((predicted-future).square().mean(1)*future_weights).sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            model.eval()
            models.append(model)
            print(name, 'seed', seed, 'fit completed', flush=True)
        ensembles[name] = models
    development = {}
    for name, models in ensembles.items():
        scores = probabilities(dev_data, models, linear=name == 'matched_linear')
        threshold, baseline, result = choose_threshold(dev, scores, original['baseline_threshold'])
        development[name] = dict(threshold=threshold, results=result)
        torch.save(dict(schema='c3_causal_gru_v1', variant=name, states=[model.state_dict() for model in models],
            projection=projection, threshold=threshold, plan_sha256=sha256(args.out/'plan.json'), encoder=receipt),
            args.out/f'{name}.pt')
        print('development', name, 'hits', result['contact_hits'], 'controls', result['negative_false_alarms'],
            'off-window', result['off_window_warnings'], flush=True)
    choice = max(development, key=lambda n: (development[n]['results']['contact_hits'],
        -development[n]['results']['negative_false_alarms'], -development[n]['results']['off_window_warnings']))
    write_json(args.out/'development.json', dict(selected=choice, trials=development, baseline=baseline,
        fit_sources=len(fit), positive=int((targets == 1).sum()), negative=int((targets == 0).sum()),
        future_targets=int((future_weights > 0).sum()), pca_explained_variance=projection['explained_variance']))
    cohorts = [('redid', [c for c in original['contexts'] if c['role'] == 'external_evaluation'],
        original['external_labels'], args.original_features, original_receipt)]
    for name, path, directory in (('long_controls', args.control_manifest, args.control_features),
            ('later_controls', args.extra_control_manifest, args.extra_control_features)):
        payload = json.loads(path.read_text())
        provenance = json.loads((directory/'encoding.json').read_text())
        if (provenance['input_manifest_sha256'] != sha256(path)
                or any(provenance[k] != receipt[k] for k in ENCODER_FIELDS)
                or {c['group'] for c in payload['contexts']} & {c['group'] for c in fit+dev}):
            raise ValueError('Diagnostic inputs overlap fitting or use different feature provenance')
        validate_control_sources(payload['contexts'], payload['external_labels'], all_rows)
        cohorts.append((name, payload['contexts'], payload['external_labels'], directory, provenance))
    diagnostics = {}
    for name, contexts, labels, directory, provenance in cohorts:
        data = tables(contexts, directory, provenance, projection)
        reports = {}
        reports['current_stgcn'], _ = replay(contexts, current_scores(contexts), labels, original['baseline_threshold'])
        for model_name, models in ensembles.items():
            report, timeline = replay(contexts, probabilities(data, models, linear=model_name == 'matched_linear'),
                labels, development[model_name]['threshold'])
            reports[model_name] = report
            write_csv(args.out/f'{name}_{model_name}_scores.csv', timeline)
        diagnostics[name] = reports
        print(name, {n: dict(hits=r['contact_hits'], alarms=r['negative_false_alarms'],
            off_window=r['off_window_warnings']) for n, r in reports.items()}, flush=True)
    write_json(args.out/'diagnostics.json', dict(selected=choice, diagnostics=diagnostics,
        interpretation='Repeated diagnostics; no external fitting/threshold selection; no verified precursor labels',
        test_sources_used=0, default_changed=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'features', 'control-manifest', 'control-features', 'extra-control-manifest', 'extra-control-features', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--original', type=Path, default=Path('outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json'))
    parser.add_argument('--original-features', type=Path, default=Path('outputs/first_contact_full_v1/cpu128_embeddings'))
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--representation', choices=('pca', 'learned'), default='pca')
    arguments = parser.parse_args()
    if arguments.epochs < 1:
        parser.error('Use a positive fixed epoch count')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(arguments)
