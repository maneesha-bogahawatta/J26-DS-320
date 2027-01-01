"""Exploratory contact-timed RGB training with full-recording replay.

Published Re-DID first-contact boundaries supervise this separate experiment.
No human-verified aggression cues are implied. Previously inspected sources make
this a development diagnostic, not an independent final evaluation.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.compare_first_contact import replay, LOCKED
from src.lock_splits import load_locked
from src.cpu_early_fusion import features_for
from src.foundation_io import sha256, write_json
from src.vjepa_contact_probe import current_scores, fitted_head, forecasts


BASE = Path('outputs/first_contact_full_v1')
SOURCE = BASE/'colab_bundle/gpu_inputs/benchmark.json'
EMBEDDINGS = BASE/'cpu128_embeddings'
FULL_RUNS = ('whole_recording_pilot_v1', 'whole_recording_expanded_v1',
             'whole_recording_long_control_v1')
BASELINE = Path('weights/baseline_weak_onset_guarded_v1.pt')
DANCING_ROOT = Path('outputs/redid_dancing_screen_v1')


def target(lead, control=False):
    if control:
        return 0
    if 1.1 <= lead <= 2.9:
        return 1
    if 3.1 <= lead <= 6.5:
        return 0
    return None


def prepared_context(context, contact):
    result = copy.deepcopy(context)
    result['onset'] = contact
    for row in result['records']:
        row['train_target'] = target(contact-row['t_s']) if contact is not None else 0
    return result


def order(key):
    return hashlib.sha256(('c3-redid-contact-rgb-v1:'+key).encode()).hexdigest()


def threshold_on_dev(contexts, scores, labels, baseline_threshold, *, limits=None):
    reference, _ = replay(contexts, current_scores(contexts), labels, baseline_threshold,
                          scene_identity=True)
    choices = []
    if limits is not None:
        reference = {**reference, **limits}
    for value in (*np.linspace(.05, .95, 91), 1.000001):
        report, _ = replay(contexts, scores, labels, float(value), scene_identity=True)
        if (report['negative_false_alarms'] <= reference['negative_false_alarms']
                and report['off_window_warnings'] <= reference['off_window_warnings']):
            choices.append((first_warning_audit(report)['timely'], -report['negative_false_alarms'],
                            -report['off_window_warnings'], float(value), report))
    return max(choices, key=lambda row: row[:4]), reference


def causal_change(contexts, scores, minimum_history=1.2, maximum_history=4.0):
    """Current risk minus median earlier risk from this same recording."""
    result = []
    for context, values in zip(contexts, scores, strict=True):
        changed = []
        for index, (record, value) in enumerate(zip(context['records'], values, strict=True)):
            t = record['t_s']
            earlier = [prior for row, prior in zip(context['records'][:index], values[:index], strict=True)
                       if prior is not None and row['segment_id'] == record['segment_id']
                       and minimum_history <= t-row['t_s'] <= maximum_history]
            changed.append(float(value-np.median(earlier)) if value is not None and len(earlier) >= 2 else None)
        result.append(changed)
    return result


def change_threshold(dev, scores, labels, reference):
    choices = []
    for threshold in (*np.linspace(.01, .5, 50), 1.000001):
        report, _ = replay(dev, scores, labels, float(threshold), scene_identity=True)
        if (report['negative_false_alarms'] <= reference['negative_false_alarms']
                and report['off_window_warnings'] <= reference['off_window_warnings']):
            choices.append((first_warning_audit(report)['timely'], -report['negative_false_alarms'],
                            -report['off_window_warnings'], float(threshold), report))
    return max(choices, key=lambda row: row[:4])


def first_warning_audit(summary):
    """Count only the first warning in each positive complete recording."""
    outcomes = []
    for source in summary['sources']:
        contact = source['contact_s']
        if contact is None:
            continue
        first = source['warnings'][0] if source['warnings'] else None
        lead = contact-first if first is not None else None
        outcomes.append(dict(source=source['source'], first_warning_s=first,
                             first_lead_s=lead,
                             timely=lead is not None and 1. <= lead <= 3.,
                             premature=lead is not None and lead > 3.,
                             late=lead is not None and lead < 1.))
    return dict(events=len(outcomes), timely=sum(r['timely'] for r in outcomes),
                premature=sum(r['premature'] for r in outcomes),
                late=sum(r['late'] for r in outcomes), sources=outcomes)


def run(out, dance_hard_negative=False, *, augment=None, hard_negative_strength=0.,
        experiment=None, extra_features=None, fit_only=False, contact_fold=None):
    manifest = json.loads(SOURCE.read_text())
    receipt = json.loads((EMBEDDINGS/'encoding.json').read_text())
    if receipt['input_manifest_sha256'] != sha256(SOURCE):
        raise ValueError('RGB embeddings do not match source manifest')
    labels = manifest['external_labels']
    full = []
    for name in FULL_RUNS:
        root = Path('outputs')/name
        info = json.loads((root/'inputs/benchmark.json').read_text())
        encoding = json.loads((root/'features/encoding.json').read_text())
        if encoding['input_manifest_sha256'] != sha256(root/'inputs/benchmark.json'):
            raise ValueError(f'Full recording feature provenance changed: {name}')
        full.append((name, root, info['contexts'], encoding))
    holdout = {c['video_id'] for _, _, contexts, _ in full for c in contexts}
    if len(holdout) != sum(len(c) for _, _, c, _ in full):
        raise ValueError('Duplicate full recording source')
    cropped = [c for c in manifest['contexts'] if c['role']=='external_evaluation']
    if contact_fold is not None:
        if not fit_only:
            raise ValueError('Custom folds require separate held-out evaluation')
        available = {c['video_id'] for c in cropped if labels[c['video_id']]['kind']=='redid_contact'}
        fit_keys, dev_keys, test_keys = map(set, contact_fold)
        if (not fit_keys or len(dev_keys)!=4 or not test_keys or
                fit_keys | dev_keys | test_keys != available or
                len(fit_keys)+len(dev_keys)+len(test_keys)!=len(available)):
            raise ValueError('Incomplete or overlapping contact fold')
        holdout = (holdout - available) | test_keys
    fights = sorted((c for c in cropped if labels[c['video_id']]['kind']=='redid_contact'
                     and c['video_id'] not in holdout), key=lambda c: order(c['video_id']))
    if manifest['locked_manifest_sha256'] != sha256(LOCKED):
        raise ValueError('Locked split changed')
    training = {r['video_id']: r for r in load_locked(LOCKED) if r['split']=='train'}
    controls = {'fit': [], 'dev': []}
    labels = dict(labels)
    for c in manifest['contexts']:
        key = c['video_id']
        if c['role'] not in controls or not key.startswith('n_'):
            continue
        if (key not in training or key in holdout or training[key]['leakage_group'] != c['group']
                or json.loads(training[key]['intervals']) or c['onset'] is not None):
            raise ValueError('Invalid UBI training control')
        controls[c['role']].append(c)
        labels[key] = dict(kind='ubi_train_weak_control', contact_s=None)
    if len(fights) < 12 or not all(controls.values()):
        raise ValueError('Insufficient source-separated fitting/development contexts')
    dev_fights, fit_fights = fights[:4], fights[4:]
    if contact_fold is not None:
        dev_fights = [c for c in fights if c['video_id'] in dev_keys]
        fit_fights = [c for c in fights if c['video_id'] in fit_keys]
    dev_controls, fit_controls = controls['dev'], controls['fit']
    fit_raw = fit_fights+fit_controls
    dev_raw = dev_fights+dev_controls
    groups = [{c['group'] for c in part} for part in (fit_raw, dev_raw)]
    eval_groups = {c['group'] for _, _, contexts, _ in full for c in contexts}
    if contact_fold is not None:
        eval_groups = {c['group'] for _, _, contexts, _ in full for c in contexts
                       if c['video_id'] not in available}
        eval_groups.update(c['group'] for c in cropped if c['video_id'] in test_keys)
    if groups[0] & groups[1] or groups[0] & eval_groups or groups[1] & eval_groups:
        raise ValueError('Source groups overlap fit, development or replay')
    fit = [prepared_context(c, labels[c['video_id']]['contact_s']) for c in fit_raw]
    dev = [prepared_context(c, labels[c['video_id']]['contact_s']) for c in dev_raw]
    dance_holdout = []
    dance_receipt = None
    if dance_hard_negative:
        dance_manifest = DANCING_ROOT/'inputs/benchmark.json'
        dance_data = json.loads(dance_manifest.read_text())
        dance_receipt = json.loads((DANCING_ROOT/'features/encoding.json').read_text())
        if dance_receipt['input_manifest_sha256'] != sha256(dance_manifest):
            raise ValueError('Dancing embeddings do not match their input manifest')
        if any(receipt[k] != dance_receipt[k] for k in
               ('model', 'upstream_rev', 'weights_sha256', 'crop_size', 'algorithm')):
            raise ValueError('Dancing embedding encoder differs from fight encoder')
        dancing = sorted(dance_data['contexts'], key=lambda c: c['video_id'])
        if len(dancing) != 4 or any(c['group'] in groups[0] | groups[1] | eval_groups for c in dancing):
            raise ValueError('Expected four distinct publisher dancing source groups')
        fit.extend(prepared_context(c, None) for c in dancing[:2])
        dance_holdout = dancing[2:]
    def original_loader(context, directory, provenance):
        if extra_features is not None and context['video_id'] in extra_features:
            return extra_features[context['video_id']]
        if context['video_id'].startswith('dancing_'):
            return features_for(context, DANCING_ROOT/'features', dance_receipt, pose=False)
        return features_for(context, directory, provenance, pose=False)
    def loader(context, directory, provenance):
        result = original_loader(context, directory, provenance)
        if experiment is not None and hasattr(experiment, 'transform'):
            return experiment.transform(context, *result)
        return result
    extra = None
    if augment is not None:
        extra = augment(fit, manifest, receipt, training, groups[0] | groups[1] | eval_groups |
                        {c['group'] for c in fit + dance_holdout})
    if experiment is not None:
        head, counts = experiment.fit(fit, EMBEDDINGS, receipt, loader)
    else:
        head, counts = fitted_head(fit, EMBEDDINGS, receipt, feature_loader=loader,
                               hard_negative_strength=hard_negative_strength,
                               penalty=1., rank_weight=.5, pairwise_ranking=True,
                               negative_domain_prefix='dancing_' if dance_hard_negative else None,
                               negative_domain_share=.25 if dance_hard_negative else None)
    baseline_threshold = torch.load(BASELINE, weights_only=True, map_location='cpu')['thresholds'][0]
    dev_labels = {c['video_id']: labels[c['video_id']] for c in dev}
    if experiment is not None and hasattr(experiment, 'select'):
        head, counts['development_screen'] = experiment.select(
            head, dev, dev_labels, baseline_threshold, loader, receipt)
    dev_scores = forecasts(dev, head, EMBEDDINGS, receipt, feature_loader=loader)
    choice, reference = threshold_on_dev(dev, dev_scores, dev_labels, baseline_threshold,
        limits=experiment.limits if experiment else None)
    threshold = choice[3]
    change_choice = change_threshold(dev, causal_change(dev, dev_scores), dev_labels, reference)
    change_limit = change_choice[3]
    out.mkdir(parents=True, exist_ok=False)
    if extra is not None:
        write_json(out/'provisional.json', extra)
    status = 'ai_provisional_plus_contact' if extra is not None else 'publisher_first_contact_no_verified_precursor_cues'
    with (out/'experimental_head.pt').open('xb') as stream:
        torch.save(dict(schema=experiment.schema if experiment else 'c3_exploratory_redid_contact_rgb_v1',
                        state=head.state_dict(), label_status=status,
                        threshold=threshold, source_manifest_sha256=sha256(SOURCE),
                        embedding_receipt_sha256=sha256(EMBEDDINGS/'encoding.json'),
                        fit_ids=[c['video_id'] for c in fit], dev_ids=[c['video_id'] for c in dev]), stream)
    if fit_only:
        write_json(out/'fit.json', dict(fit_counts=counts, development=first_warning_audit(choice[4]),
            label_status=status, locked_test_used=False, full_replays_executed=False))
        return
    results = {}
    for name, root, contexts, encoding in full:
        run_labels = {c['video_id']: labels.get(c['video_id'],
            dict(kind='ubi_no_fight_control', contact_s=None)) for c in contexts}
        if any(c['video_id'] in {f['video_id'] for f in fit+dev} for c in contexts):
            raise ValueError('Fitted/development source in full replay')
        raw_scores = forecasts(contexts, head, root/'features', encoding, feature_loader=loader)
        candidate, _ = replay(contexts, raw_scores, run_labels, threshold, scene_identity=True)
        change, _ = replay(contexts, causal_change(contexts, raw_scores), run_labels,
                           change_limit, scene_identity=True)
        baseline, _ = replay(contexts, current_scores(contexts), run_labels,
                             baseline_threshold, scene_identity=True)
        results[name] = dict(candidate=candidate, causal_change=change, baseline=baseline,
                             first_warning={kind: first_warning_audit(report) for kind, report in
                                            [('candidate', candidate), ('causal_change', change),
                                             ('baseline', baseline)]},
                             manifest_sha256=sha256(root/'inputs/benchmark.json'),
                             encoding_sha256=sha256(root/'features/encoding.json'))
    dancing_result = None
    if dance_holdout:
        dance_labels = {c['video_id']: dict(kind='publisher_dancing_control', contact_s=None)
                        for c in dance_holdout}
        dance_scores = forecasts(dance_holdout, head, DANCING_ROOT/'features', dance_receipt,
                                 feature_loader=loader)
        dancing_result, _ = replay(dance_holdout, dance_scores, dance_labels, threshold,
                                   scene_identity=True)
    write_json(out/'results.json', dict(schema=experiment.schema if experiment else 'c3_redid_rgb_contact_pilot_v1',
        label_status=status,
        independence='reused_previously_inspected_diagnostics_not_final_test',
        locked_test_used=False, default_model_changed=False,
        source_manifest_sha256=sha256(SOURCE), feature_receipt_sha256=sha256(EMBEDDINGS/'encoding.json'),
        fit_ids=[c['video_id'] for c in fit], dev_ids=[c['video_id'] for c in dev],
        fit_counts=counts, dance_hard_negative=dance_hard_negative, hard_negative_strength=hard_negative_strength,
        selection_metric='first_warning_recall', locked_manifest_sha256=sha256(LOCKED),
        development_first_warning=first_warning_audit(choice[4]),
        dance_holdout=dancing_result,
        development=dict(candidate=choice[4], causal_change=change_choice[4],
            baseline=reference, threshold=threshold, change_threshold=change_limit), full_replays=results))
    print(json.dumps(dict(fit=counts, dev_first_hits=choice[0],
        threshold=threshold, change_threshold=change_limit,
        full={name: {kind: (r[kind]['contact_hits'], r[kind]['off_window_warnings'],
             r[kind]['negative_false_alarms']) for kind in ('candidate', 'causal_change', 'baseline')}
             for name, r in results.items()},
        dance_holdout_alerts=dancing_result['negative_false_alarms'] if dancing_result else None)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/redid_rgb_contact_pilot_v1'))
    parser.add_argument('--dance-hard-negative', action='store_true')
    torch.set_num_threads(4)
    args = parser.parse_args()
    run(args.out, args.dance_hard_negative)
