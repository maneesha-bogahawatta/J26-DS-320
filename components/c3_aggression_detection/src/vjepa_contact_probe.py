"""Fit on UBI train sources, freeze on internal development, then compare on Re-DID."""

import argparse
from collections import Counter
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.compare_first_contact import replay
from src.early_onset_experiment import fit_readout
from src.foundation_io import sha256, write_csv, write_json
from src.rgb_onset_pilot import LinearReadout


def load_features(context, directory, receipt):
    key = context['video_id']
    path = directory/f'{key}.npz'
    if sha256(path) != receipt['embeddings_sha256'][key]:
        raise ValueError(f'Feature receipt differs from saved embeddings: {key}')
    with np.load(path, allow_pickle=False) as data:
        indices, values = data['indices'], data['embeddings']
    if (values.ndim != 2 or not np.isfinite(values).all() or indices.shape != (len(values),)
            or (len(indices) and (min(indices) < 0 or max(indices) >= len(context['records']) or np.any(np.diff(indices) <= 0)))):
        raise ValueError(f'Invalid decision features: {key}')
    return indices, values


def hard_negative_weights(weights, targets, groups, probabilities, strength):
    """Emphasize fitting-only hard negatives, preserving every source/class mass."""
    if strength < 0 or not torch.isfinite(probabilities).all():
        raise ValueError('Hard-negative strength and fitting scores must be valid')
    updated = weights.clone()
    for group in sorted(set(groups)):
        mask = torch.tensor([source == group for source in groups]) & (targets == 0)
        if mask.any():
            mass = weights[mask].sum()
            updated[mask] *= 1. + strength*probabilities[mask].detach().square()
            updated[mask] *= mass/updated[mask].sum()
    return updated


def domain_balanced_weights(weights, targets, groups, domain_group, domain_share):
    """Allocate each class a fixed auxiliary share without duplicating sources."""
    if not 0. < domain_share < 1.:
        raise ValueError('Auxiliary class mass must lie strictly between zero and one')
    result = weights.clone()
    auxiliary = torch.tensor([group == domain_group for group in groups])
    for label in (0, 1):
        mask = targets == label
        if not (mask & auxiliary).any() or not (mask & ~auxiliary).any():
            raise ValueError('Both classes must exist in the original and auxiliary domains')
        mass = weights[mask].sum()
        for domain_mask, share in ((auxiliary, domain_share), (~auxiliary, 1.-domain_share)):
            selected = mask & domain_mask
            result[selected] *= mass*share/result[selected].sum()
    return result


def temporal_ranking_pairs(labels, timeline):
    """Pair near-onset examples only with earlier negatives from the same scene/context."""
    if len(labels) != len(timeline) or any(not math.isfinite(t) for _, _, t in timeline):
        raise ValueError('Ranking requires matching, finite source timelines')
    contexts = defaultdict(list)
    for index, (source, scene, t) in enumerate(timeline):
        contexts[source, scene].append(index)
    pairs = []
    for indices in contexts.values():
        positive = [i for i in indices if labels[i] == 1]
        if not positive:
            continue
        first_near = min(timeline[i][2] for i in positive)
        earlier = [i for i in indices if labels[i] == 0 and timeline[i][2] < first_near]
        if earlier:
            pairs.append((positive, earlier))
    return pairs


def fitted_head(fit, directory, receipt, *, feature_loader=load_features, rank_weight=0.,
                hard_negative_strength=0., penalty=.1, domain_group=None, domain_share=None,
                negative_domain_prefix=None, negative_domain_share=None,
                pairwise_ranking=False, rank_margin=0.):
    samples, timeline = [], []
    for context in fit:
        indices, values = feature_loader(context, directory, receipt)
        for index, features in zip(indices, values, strict=True):
            label = context['records'][index]['train_target']
            if label in (0, 1):
                samples.append((context['group'], label, features))
                if pairwise_ranking:
                    row = context['records'][index]
                    timeline.append((context['video_id'], row['segment_id'], float(row['t_s'])))
    if {label for _, label, _ in samples} != {0, 1}:
        raise ValueError('Published UBI weak onset fitting requires both labels')
    strata = Counter((group, label) for group, label, _ in samples)
    class_groups = Counter(label for _, label in strata)
    weights = torch.tensor([.5/(strata[group, label]*class_groups[label]) for group, label, _ in samples])
    features = torch.from_numpy(np.stack([value for _, _, value in samples]))
    targets = torch.tensor([label for _, label, _ in samples], dtype=torch.float32)
    if domain_group is not None:
        weights = domain_balanced_weights(weights, targets, [group for group, _, _ in samples],
            domain_group, domain_share)
    if negative_domain_prefix is not None:
        if not 0. < negative_domain_share < 1.:
            raise ValueError('Negative-only domain weight must lie between zero and one')
        auxiliary = torch.tensor([group.startswith(negative_domain_prefix) for group, _, _ in samples])
        negative = targets == 0
        if (auxiliary & ~negative).any() or not (auxiliary & negative).any() or not (~auxiliary & negative).any():
            raise ValueError('Negative-only transfer requires exclusively negative auxiliary samples')
        mass = weights[negative].sum()
        for selected, share in ((auxiliary & negative, negative_domain_share),
                (~auxiliary & negative, 1.-negative_domain_share)):
            weights[selected] *= mass*share/weights[selected].sum()
    head = LinearReadout(features.shape[1]).eval()
    head.mean.copy_(features.mean(0))
    head.scale.copy_(features.std(0, correction=0).clamp_min(.01))
    pairs = []
    if rank_weight:
        if pairwise_ranking:
            pairs = temporal_ranking_pairs([label for _, label, _ in samples], timeline)
        else:
            for group in sorted({group for group, _, _ in samples}):
                positive = [i for i, (source, label, _) in enumerate(samples) if source == group and label == 1]
                negative = [i for i, (source, label, _) in enumerate(samples) if source == group and label == 0]
                if positive and negative:
                    pairs.append((positive, negative))
        if not pairs:
            raise ValueError('Ranking requires fitting sources with both earlier and near-onset samples')
    ranking = dict(pairwise_ranking=True, rank_margin=rank_margin) if pairwise_ranking else {}
    fit_readout(head, features, targets, weights, pairs, penalty=penalty, rank_weight=rank_weight, **ranking)
    if hard_negative_strength:
        with torch.inference_mode():
            probabilities = head(features).sigmoid()
        weights = hard_negative_weights(weights, targets, [group for group, _, _ in samples],
            probabilities, hard_negative_strength)
        fit_readout(head, features, targets, weights, pairs, penalty=penalty, rank_weight=rank_weight, **ranking)
    return head, dict(positive=int(targets.sum()), negative=int((1-targets).sum()))


@torch.inference_mode()
def forecasts(contexts, head, directory, receipt, *, feature_loader=load_features):
    output = []
    for context in contexts:
        indices, values = feature_loader(context, directory, receipt)
        results = [None]*len(context['records'])
        for index, value in zip(indices, head(torch.from_numpy(values)).sigmoid().tolist(), strict=True):
            results[index] = value
        output.append(results)
    return output


def current_scores(contexts):
    return [[row['score'] for row in context['records']] for context in contexts]


def choose_threshold(dev, scores, baseline_threshold):
    eligible = [i for i, row in enumerate(dev) if row['onset'] is None
        or row['start'] <= row['onset']-3. < row['onset'] < row['end']]
    dev = [dev[i] for i in eligible]
    scores = [scores[i] for i in eligible]
    targets = {row['video_id']: dict(contact_s=row['onset'], frame_interval_s=0., kind='ubi_development_proxy') for row in dev}
    reference, _ = replay(dev, current_scores(dev), targets, baseline_threshold)
    choices = []
    for threshold in [*np.linspace(.05, .95, 91), 1.000001]:
        report, _ = replay(dev, scores, targets, float(threshold))
        if (report['negative_false_alarms'] <= reference['negative_false_alarms']
                and report['off_window_warnings'] <= reference['off_window_warnings']):
            choices.append(((report['contact_hits'], -report['negative_false_alarms'],
                -report['off_window_warnings'], float(threshold)), report))
    policy, selected = max(choices, key=lambda pair: pair[0])
    return policy[-1], reference, selected


def compare(args):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    if (manifest['schema'] != 'c3_vjepa_contact_input_v1' or receipt['model'] != 'V-JEPA 2.1 ViT-B/16'
            or receipt['input_manifest_sha256'] != sha256(args.manifest)):
        raise ValueError('Expected V-JEPA embeddings for this exact benchmark bundle')
    contexts = manifest['contexts']
    fit = [row for row in contexts if row['role'] == 'fit']
    dev = [row for row in contexts if row['role'] == 'dev']
    labels = manifest['external_labels']
    external = [row for row in contexts if row['role'] == 'external_evaluation']
    groups = [{row['group'] for row in split} for split in (fit, dev, external)]
    sources = {row['video_id'] for row in contexts}
    if (len(sources) != len(contexts) or sources != set(receipt['embeddings_sha256'])
            or any(a & b for i, a in enumerate(groups) for b in groups[:i])
            or set(labels) != {row['video_id'] for row in external} or not all(groups)
            or len(fit)+len(dev)+len(external) != len(contexts)):
        raise ValueError('Sources must remain separated across fit, development and external replays')
    candidate, fitting = fitted_head(fit, args.features, receipt)
    threshold, dev_current, dev_candidate = choose_threshold(dev, forecasts(dev, candidate, args.features, receipt),
        manifest['baseline_threshold'])
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'frozen_readout.pt').open('xb') as stream:
        torch.save(dict(state=candidate.state_dict(), threshold=threshold, feature_provenance=receipt), stream)
    write_json(args.out/'selection.json', dict(fit=fitting, dev_baseline=dev_current, dev_candidate=dev_candidate,
        frozen_before_external_scoring=True, ubi_test_used=False))
    baseline, _ = replay(external, current_scores(external), labels, manifest['baseline_threshold'])
    learned, timeline = replay(external, forecasts(external, candidate, args.features, receipt), labels, threshold)
    write_json(args.out/'comparison.json', dict(current_stgcn=baseline, vjepa21=learned, encoder=receipt,
        checkpoint_sha256=manifest['checkpoint_sha256'], annotation_sha256=manifest['annotation_sha256'],
        published_contact_table_sha256=manifest.get('published_contact_table_sha256'),
        redid_media_receipt_sha256=manifest.get('redid_media_receipt_sha256'),
        negative_domain='Short UBI validation no-fight controls', notes='Warning lead is source-video time'))
    write_csv(args.out/'vjepa_scores.csv', timeline)
    for name, report in (('current ST-GCN', baseline), ('V-JEPA 2.1', learned)):
        print(name, {key: val for key, val in report.items() if key != 'sources'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    compare(parser.parse_args())
