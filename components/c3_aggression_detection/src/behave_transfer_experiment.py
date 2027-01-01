"""Source-safe BEHAVE weak-proxy transfer with UBI-only development selection."""

import argparse
import json
from pathlib import Path

import torch

from src.compare_first_contact import replay
from src.cpu_early_fusion import features_for
from src.foundation_io import sha256, write_csv, write_json
from src.lock_splits import load_locked
from src.prepare_behave_transfer import GROUP
from src.prepare_rwf_negatives import PREFIX, source_group
from src.vjepa_contact_probe import choose_threshold, current_scores, fitted_head, forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS


def experiment(args):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    auxiliary_path = args.auxiliary/'inputs/benchmark.json'
    auxiliary = json.loads(auxiliary_path.read_text())
    aux_receipt = json.loads((args.auxiliary_features/'encoding.json').read_text())
    release = json.loads((args.auxiliary/'release.json').read_text())
    if (receipt['input_manifest_sha256'] != sha256(args.manifest)
            or aux_receipt['input_manifest_sha256'] != sha256(auxiliary_path)
            or auxiliary['release_sha256'] != sha256(args.auxiliary/'release.json')
            or auxiliary['sampling_plan_sha256'] != sha256(args.auxiliary/'sampling_plan.json')
            or any(sha256(args.auxiliary/'raw'/name) != digest for name, digest in release['files'].items())
            or any(receipt[key] != aux_receipt[key] for key in ENCODER_FIELDS)
            or manifest['locked_manifest_sha256'] != sha256(args.locked)):
        raise ValueError('Original data, publisher release or encoder provenance changed')
    fit, dev, external = ([c for c in manifest['contexts'] if c['role'] == role]
        for role in ('fit', 'dev', 'external_evaluation'))
    rows = {row['video_id']: row for row in load_locked(args.locked) if row['split'] == 'train'}
    if (any(c['video_id'] not in rows or rows[c['video_id']]['leakage_group'] != c['group'] for c in fit+dev)
            or {c['group'] for c in fit} & {c['group'] for c in dev+external}
            or {c['group'] for c in dev} & {c['group'] for c in external}
            or GROUP in {c['group'] for c in manifest['contexts']}
            or not auxiliary['contexts'] or any(c['role'] != 'fit' or c['group'] != GROUP
                or c['label_status'] != 'weak_activity_proxy' for c in auxiliary['contexts'])):
        raise ValueError('Transfer requires fitting-only auxiliary sources and separated UBI groups')
    negatives, negative_receipt = [], None
    if bool(args.negative_inputs) != bool(args.negative_features):
        raise ValueError('Supply both negative inputs and their embeddings')
    if args.negative_inputs:
        negative_manifest = json.loads((args.negative_inputs/'benchmark.json').read_text())
        negative_receipt = json.loads((args.negative_features/'encoding.json').read_text())
        negatives = negative_manifest['contexts']
        expected_root = Path('data/dataset/RWF-2000/train/NonFight').resolve()
        if (negative_manifest['roster_sha256'] != sha256(args.negative_inputs/'roster.json')
                or negative_receipt['input_manifest_sha256'] != sha256(args.negative_inputs/'benchmark.json')
                or any(negative_receipt[key] != receipt[key] for key in ENCODER_FIELDS)
                or any(c['role'] != 'fit' or c['label_status'] != 'weak_scene_negative'
                    or Path(c['source_file']).resolve().parent != expected_root
                    or source_group(Path(c['source_file'])) != c['group']
                    or sha256(c['source_file']) != c['source_sha256']
                    or any(record['train_target'] != 0 for record in c['records']) for c in negatives)
                or {c['group'] for c in negatives} & {c['group'] for c in manifest['contexts']+auxiliary['contexts']}):
            raise ValueError('RWF negatives must be unchanged, fitting-only publisher NonFight sources')
    args.out.mkdir(parents=True, exist_ok=False)
    variants = {'ubi_only': None, 'behave_share_10pct': .1, 'behave_share_25pct': .25}
    if negatives:
        variants = {'ubi_behave_control': None, 'rwf_negative_10pct': .1, 'rwf_negative_25pct': .25}
    write_json(args.out/'plan.json', dict(variants=variants, rank_weight=.1, hard_negative_strength=3.,
        penalty=.3, label_status='weak publisher activity-onset proxies; contact not verified',
        selection='UBI development hits, then fewer control alarms, then fewer off-window warnings; ties keep first control variant',
        ubi_manifest_sha256=sha256(args.manifest), aux_manifest_sha256=sha256(auxiliary_path),
        aux_encoding_sha256=sha256(args.auxiliary_features/'encoding.json'),
        negative_manifest_sha256=sha256(args.negative_inputs/'benchmark.json') if negatives else None,
        negative_encoding_sha256=sha256(args.negative_features/'encoding.json') if negatives else None,
        negative_share_semantics='RWF fraction of negative-class weight after BEHAVE balancing; positive weights unchanged'
            if negatives else None,
        locked_test_used=False))
    aux_ids = {c['video_id'] for c in auxiliary['contexts']}
    negative_ids = {c['video_id'] for c in negatives}

    def loader(context, directory, provenance):
        if context['video_id'] in aux_ids:
            directory, provenance = args.auxiliary_features, aux_receipt
        if context['video_id'] in negative_ids:
            directory, provenance = args.negative_features, negative_receipt
        return features_for(context, directory, provenance, pose=False)

    heads, development = {}, {}
    for name, share in variants.items():
        selected_fit = fit if share is None else fit+auxiliary['contexts']
        kwargs = {} if share is None else dict(domain_group=GROUP, domain_share=share)
        if negatives:
            selected_fit = fit+auxiliary['contexts']+(negatives if share is not None else [])
            kwargs = dict(domain_group=GROUP, domain_share=.1)
            if share is not None:
                kwargs.update(negative_domain_prefix=PREFIX, negative_domain_share=share)
        head, counts = fitted_head(selected_fit, args.features, receipt, feature_loader=loader,
            rank_weight=.1, hard_negative_strength=3., penalty=.3, **kwargs)
        threshold, baseline_dev, selected = choose_threshold(dev,
            forecasts(dev, head, args.features, receipt, feature_loader=loader), manifest['baseline_threshold'])
        heads[name] = (head, threshold)
        development[name] = dict(counts=counts, threshold=threshold, results=selected)
        print(name, 'development hits', selected['contact_hits'], 'false', selected['negative_false_alarms'],
            'off-window', selected['off_window_warnings'], flush=True)
    choice = max(development, key=lambda name: (development[name]['results']['contact_hits'],
        -development[name]['results']['negative_false_alarms'], -development[name]['results']['off_window_warnings']))
    head, threshold = heads[choice]
    torch.save(dict(schema='c3_behave_transfer_v1', state=head.state_dict(), threshold=threshold,
        selected=choice, plan_sha256=sha256(args.out/'plan.json'), encoding=receipt), args.out/'candidate.pt')
    write_json(args.out/'development.json', dict(selected=choice, trials=development, current_stgcn=baseline_dev))
    control_manifest = json.loads(args.control_manifest.read_text())
    control_receipt = json.loads((args.control_features/'encoding.json').read_text())
    if (control_receipt['input_manifest_sha256'] != sha256(args.control_manifest)
            or any(control_receipt[key] != receipt[key] for key in ENCODER_FIELDS)
            or {c['group'] for c in control_manifest['contexts']} & {c['group'] for c in fit+dev+auxiliary['contexts']}):
        raise ValueError('Control sources or embedding provenance are incompatible')
    diagnostics = {}
    for name, contexts, labels, directory, provenance in (
        ('redid', external, manifest['external_labels'], args.features, receipt),
        ('long_controls', control_manifest['contexts'], control_manifest['external_labels'],
            args.control_features, control_receipt)):
        report, timeline = replay(contexts, forecasts(contexts, head, directory, provenance,
            feature_loader=loader), labels, threshold)
        baseline, _ = replay(contexts, current_scores(contexts), labels, manifest['baseline_threshold'])
        diagnostics[name] = dict(candidate=report, current_stgcn=baseline)
        write_csv(args.out/f'{name}_timeline.csv', timeline)
        print(name, {k: v for k, v in report.items() if k != 'sources'}, flush=True)
    write_json(args.out/'comparison.json', dict(selected=choice, diagnostics=diagnostics,
        interpretation='Repeated diagnostic; no verified cue labels added; locked test unused'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'features', 'auxiliary', 'auxiliary-features', 'control-manifest', 'control-features', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--negative-inputs', type=Path)
    parser.add_argument('--negative-features', type=Path)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    torch.set_num_threads(2)
    experiment(parser.parse_args())
