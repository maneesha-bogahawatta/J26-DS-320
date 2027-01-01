"""Select latency changes on UBI development before repeated external replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.compare_first_contact import replay
from src.cpu_early_fusion import features_for
from src.foundation_io import sha256, write_csv, write_json
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import current_scores, forecasts


POLICIES = {
    'original': dict(policy_config={}, scene_identity=False),
    'faster_smoothing': dict(policy_config=dict(alpha=.75), scene_identity=False),
    'two_observations': dict(policy_config=dict(alpha=.75, confirmation_window=2), scene_identity=False),
    'scene_rgb': dict(policy_config=dict(alpha=.75, confirmation_window=2), scene_identity=True),
}


def evaluate(args):
    manifest = json.loads(args.manifest.read_text())
    receipt = json.loads((args.features/'encoding.json').read_text())
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if (checkpoint['schema'] != 'c3_cpu_fusion_v1' or checkpoint['input_sha256'] != sha256(args.manifest)
            or receipt != checkpoint['encoding']):
        raise ValueError('The frozen CPU candidate and embeddings must match the source manifest')
    head = LinearReadout(checkpoint['state']['mean'].numel()).eval()
    head.load_state_dict(checkpoint['state'], strict=True)

    def loader(context, directory, provenance):
        return features_for(context, directory, provenance, pose=checkpoint['mode'] == 'pose_fusion')

    dev = [c for c in manifest['contexts'] if c['role'] == 'dev'
        and (c['onset'] is None or c['start'] <= c['onset']-3. < c['onset'] < c['end'])]
    scores = forecasts(dev, head, args.features, receipt, feature_loader=loader)
    labels = {c['video_id']: dict(contact_s=c['onset'], frame_interval_s=0., kind='ubi_dev_proxy') for c in dev}
    reference, _ = replay(dev, current_scores(dev), labels, manifest['baseline_threshold'])
    trials = []
    for name, policy in POLICIES.items():
        for threshold in [*np.linspace(.05, .95, 91), 1.000001]:
            result, _ = replay(dev, scores, labels, float(threshold), **policy)
            if result['negative_false_alarms'] > reference['negative_false_alarms'] or result['off_window_warnings'] > reference['off_window_warnings']:
                continue
            trials.append((name, float(threshold), result))
    name, threshold, selection = max(trials, key=lambda t: (t[2]['contact_hits'],
        -t[2]['negative_false_alarms'], -t[2]['off_window_warnings'], t[0] == 'original', t[1]))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'frozen_policy.json', dict(name=name, threshold=threshold, policy=POLICIES[name],
        selected_on='Existing UBI internal development only', source_checkpoint_sha256=sha256(args.checkpoint),
        development_reference=reference, development_result=selection))
    print('Development selected', name, threshold, selection['contact_hits'], flush=True)
    external = [c for c in manifest['contexts'] if c['role'] == 'external_evaluation']
    external_scores = forecasts(external, head, args.features, receipt, feature_loader=loader)
    original, original_timeline = replay(external, external_scores, manifest['external_labels'], checkpoint['threshold'])
    changed, timeline = replay(external, external_scores, manifest['external_labels'], threshold, **POLICIES[name])
    write_csv(args.out/'external_policy_timeline.csv', timeline)
    audit = []
    for c in external:
        label = manifest['external_labels'][c['video_id']]
        if label['contact_s'] is None:
            continue
        contact = label['contact_s']
        rows = [r for r in original_timeline if r['source'] == c['video_id'] and 1-1e-6 <= contact-r['t_s'] <= 3+1e-6]
        crossings = [r for r in rows if r['score'] is not None and r['score'] >= checkpoint['threshold']]
        if not crossings or any(r['warning'] for r in rows):
            continue
        audit.append(dict(source=c['video_id'], target_threshold_crossings=len(crossings),
            target_identity_resets=sum(r['identity_reset'] for r in rows),
            above_smoothed_threshold=sum(r['smoothed_score'] is not None and r['smoothed_score'] >= checkpoint['threshold'] for r in rows),
            target_rows=rows))
    control = json.loads(args.control_manifest.read_text())
    control_receipt = json.loads((args.control_features/'encoding.json').read_text())
    if (control_receipt['input_manifest_sha256'] != sha256(args.control_manifest)
            or any(control_receipt[k] != receipt[k] for k in ('model','weights_sha256','crop_size','device','algorithm'))
            or {c['group'] for c in control['contexts']} & {c['group'] for c in dev}):
        raise ValueError('Control data must be separate and match the encoder contract')
    values = forecasts(control['contexts'], head, args.control_features, control_receipt, feature_loader=loader)
    old_controls, _ = replay(control['contexts'], values, control['external_labels'], checkpoint['threshold'])
    new_controls, _ = replay(control['contexts'], values, control['external_labels'], threshold, **POLICIES[name])
    write_json(args.out/'comparison.json', dict(previous=original, selected=changed,
        previous_long_controls=old_controls, selected_long_controls=new_controls,
        evaluation_scope='Repeated diagnostic corpora; all policy and threshold selection used UBI development'))
    write_json(args.out/'missed_crossings.json', dict(sources=audit))
    for label, result in (('previous',original), ('selected',changed), ('long_controls',new_controls)):
        print(label, {k:v for k,v in result.items() if k != 'sources'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','features','checkpoint','control-manifest','control-features','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    torch.set_num_threads(2)
    evaluate(parser.parse_args())
