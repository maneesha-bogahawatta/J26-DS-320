"""Causal observed-pose pair features and source-separated CPU evaluation."""
import argparse
from collections import deque
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from src.compare_first_contact import LOCKED, CHECKPOINT, replay
from src.foundation_io import sha256, write_json, write_csv
from src.lock_splits import load_locked
from src.pose_sequences import load_cache
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import fitted_head, choose_threshold, forecasts, current_scores


FEATURE_NAMES = [
    'separation', 'horizontal_separation', 'vertical_separation',
    'nearest_wrist_to_other_torso', 'raised_wrist_fraction', 'box_overlap',
    'observed_fraction', 'wrist_available', 'closing_speed', 'wrist_speed',
    'wrist_motion_available', 'previous_pair_available',
]
ROOT = Path('outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json')


def pair_observation(arrays, index):
    """Select closest shoulder-visible pair, using this frame only."""
    start, end = arrays['frame_offsets'][index:index+2]
    people = [i for i in range(start, end) if arrays['observed'][i, [5, 6]].all()
              and arrays['boxes'][i, 3]-arrays['boxes'][i, 1] > 1]
    if len(people) < 2:
        return None
    xy = arrays['raw_keypoints'][..., :2]
    centers = {i: xy[i, [5, 6]].mean(0) for i in people}
    def distance(pair):
        i, j = pair
        height = np.mean([arrays['boxes'][k, 3]-arrays['boxes'][k, 1] for k in pair])
        return np.linalg.norm(centers[i]-centers[j])/height
    pair = min(combinations(people, 2), key=lambda p: (distance(p), sorted(arrays['track_ids'][list(p)])))
    i, j = sorted(pair, key=lambda p: arrays['track_ids'][p])
    scale = float(np.mean([arrays['boxes'][k, 3]-arrays['boxes'][k, 1] for k in (i, j)]))
    delta = (centers[i]-centers[j])/scale
    wrists = {(int(arrays['track_ids'][k]), joint): xy[k, joint].copy()
              for k in (i, j) for joint in (9, 10) if arrays['observed'][k, joint]}
    wrist_distances, raised = [], []
    for k, other in ((i, j), (j, i)):
        for joint in (9, 10):
            if arrays['observed'][k, joint]:
                wrist_distances.append(np.linalg.norm(xy[k, joint]-centers[other])/scale)
                raised.append(xy[k, joint, 1] < centers[k][1])
    a, b = arrays['boxes'][i], arrays['boxes'][j]
    intersection = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0, a[2:]-a[:2]).prod()+np.maximum(0, b[2:]-b[:2]).prod()-intersection
    geometry = [np.linalg.norm(delta), abs(delta[0]), abs(delta[1]),
                min(wrist_distances, default=0), np.mean(raised) if raised else 0,
                intersection/max(union, 1), arrays['observed'][[i, j]].mean(), bool(wrists)]
    return dict(ids=(int(arrays['track_ids'][i]), int(arrays['track_ids'][j])),
                geometry=np.asarray(geometry, dtype=np.float32), wrists=wrists, scale=scale)


def interaction_features(arrays, records):
    """Four-second summaries reset with pair/scene changes, missing pairs or gaps."""
    history, features, indices = deque(), [], []
    previous = None
    for decision, row in enumerate(records):
        t = float(row['t_s'])
        frame = int(np.searchsorted(arrays['t'], t+1e-8, side='right')-1)
        if frame < 0 or t-arrays['t'][frame] > .15 or arrays['segment_id'][frame] != row['segment_id']:
            history.clear()
            previous = None
            continue
        current = pair_observation(arrays, frame)
        if current is None:
            history.clear()
            previous = None
            continue
        identity = (row['segment_id'], current['ids'])
        continuous = previous is not None and previous['identity'] == identity and 0 < t-previous['t'] <= 1
        closing, speed, speed_mask = 0., 0., False
        if continuous:
            dt = t-previous['t']
            closing = (previous['geometry'][0]-current['geometry'][0])/dt
            common = current['wrists'].keys() & previous['wrists'].keys()
            if common:
                speed = np.mean([np.linalg.norm(current['wrists'][k]-previous['wrists'][k])
                                 / (current['scale']*dt) for k in common])
                speed_mask = True
        else:
            history.clear()
        value = np.clip(np.r_[current['geometry'], closing, speed, speed_mask, continuous], -10, 10).astype(np.float32)
        history.append((t, value))
        while t-history[0][0] > 4:
            history.popleft()
        values = np.stack([v for _, v in history])
        span = t-history[0][0]
        trend = (value-values[0])/span if span > 0 else np.zeros_like(value)
        features.append(np.r_[value, values.mean(0), values.max(0), trend, span/4].astype(np.float32))
        indices.append(decision)
        previous = dict(current, identity=identity, t=t)
    return np.asarray(indices, dtype=np.int64), np.asarray(features, dtype=np.float32).reshape(-1, 49)


def cache_roster(directory):
    roster = {}
    for path in directory.glob('*.npz'):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata'].item()))
        roster[metadata['video_id']] = dict(path=str(path), cache_sha256=sha256(path),
                                           source_sha256=metadata['source_sha256'])
    return roster


def make_tables(contexts, roster, sources):
    tables, receipts = {}, {}
    for context in contexts:
        key = context['video_id']
        entry = roster[key]
        if sha256(entry['path']) != entry['cache_sha256']:
            raise ValueError('Pose cache changed')
        arrays, metadata = load_cache(entry['path'])
        if metadata['video_id'] != key or metadata['source_sha256'] != sources[key]:
            raise ValueError('Pose source mismatch')
        if metadata['extracted_start_s'] > context['start']+.05 or metadata['extracted_end_s'] < context['end']-.05:
            raise ValueError('Pose cache does not cover recording context')
        tables[key] = interaction_features(arrays, context['records'])
        receipts[key] = entry
    return tables, receipts


def run(out, manifest_path=ROOT, pose_index=Path('outputs/data_quality_v1/train_index.json'), tracking_root=None):
    manifest = json.loads(manifest_path.read_text())
    if manifest['locked_manifest_sha256'] != sha256(LOCKED) or manifest['checkpoint_sha256'] != sha256(CHECKPOINT):
        raise ValueError('Original split or baseline checkpoint changed')
    locked = {r['video_id']: r for r in load_locked(LOCKED)}
    fit = [c for c in manifest['contexts'] if c['role'] == 'fit']
    dev = [c for c in manifest['contexts'] if c['role'] == 'dev']
    if {c['group'] for c in fit} & {c['group'] for c in dev}:
        raise ValueError('Fitting and development groups overlap')
    for c in fit+dev:
        if locked[c['video_id']]['split'] != 'train' or locked[c['video_id']]['leakage_group'] != c['group']:
            raise ValueError('Fitting requires original training source groups')
    roster = json.loads(pose_index.read_text())['entries']
    source_hashes = {k:r['content_sha256'] for k,r in locked.items()}
    tables, receipts = make_tables(fit+dev, roster, source_hashes)
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(input_sha256=sha256(manifest_path), baseline_sha256=sha256(CHECKPOINT),
                pose_index_sha256=sha256(pose_index),tracking_root=str(tracking_root) if tracking_root else None,
                feature_code_sha256=sha256(__file__), pose_caches=receipts,
                labels='Existing weak UBI onset 1-3s targets; no verified precursor labels',
                feature_names=FEATURE_NAMES, temporal_history_s=4, fit_sources=len(fit),
                dev_sources=len(dev), penalties=[.1, 1., 10.], test_sources_used=0)
    write_json(out/'plan.json', plan)
    def loader(context, directory, receipt):
        return tables[context['video_id']]
    trials, models = {}, {}
    for penalty in plan['penalties']:
        head, counts = fitted_head(fit, None, None, feature_loader=loader, penalty=penalty)
        scores = forecasts(dev, head, None, None, feature_loader=loader)
        threshold, baseline, result = choose_threshold(dev, scores, manifest['baseline_threshold'])
        name = str(penalty)
        trials[name] = dict(penalty=penalty, threshold=threshold, counts=counts, results=result)
        models[name] = head
        print('development',name,counts,result['contact_hits'],result['negative_false_alarms'],threshold,flush=True)
    selected = max(trials, key=lambda k:(trials[k]['results']['contact_hits'],
        -trials[k]['results']['negative_false_alarms'], -trials[k]['results']['off_window_warnings'], float(k)))
    head, threshold = models[selected], trials[selected]['threshold']
    torch.save(dict(schema='c3_interaction_cpu_v1', state=head.state_dict(), threshold=threshold,
        plan_sha256=sha256(out/'plan.json'), selected=selected), out/'candidate.pt')
    saved = torch.load(out/'candidate.pt', map_location='cpu', weights_only=True)
    restored = LinearReadout(49).eval()
    restored.load_state_dict(saved['state'], strict=True)
    if not all(torch.equal(value, restored.state_dict()[key]) for key, value in head.state_dict().items()):
        raise ValueError('Saved candidate differs from selected model')
    head = restored
    write_json(out/'development.json',dict(selected=selected,trials=trials,current_stgcn=baseline))
    diagnostics = {}
    groups = {c['group'] for c in fit+dev}
    for name in ('expanded','coldstart','long_control'):
        original_folder = Path('outputs')/f'whole_recording_{name}_v1'
        old = json.loads((original_folder/'results.json').read_text())
        folder = tracking_root/name if tracking_root else original_folder
        context_path = folder/'contexts.json' if tracking_root else folder/'inputs/benchmark.json'
        contexts = json.loads(context_path.read_text())['contexts']
        reference_expected = json.loads((folder/'results.json').read_text())['stgcn_new_tracking'] if tracking_root else old['current_stgcn']
        labels = {s['source']:{k:s[k] for k in ('kind','contact_s','frame_interval_s','contact_frame') if k in s}
                  for s in old['current_stgcn']['sources']}
        if groups & {c['group'] for c in contexts}:
            raise ValueError('Evaluation source overlap')
        groups.update(c['group'] for c in contexts)
        roster = cache_roster(folder/'pose')
        redid = json.loads(Path('outputs/first_contact_full_v1/redid/download.json').read_text())
        source_hashes.update({Path(r['file']).stem:r['sha256'] for r in redid['members']})
        if any(locked[c['video_id']]['split'] != 'val' for c in contexts if c['video_id'] in locked):
            raise ValueError('Control source must belong to validation')
        table, receipt = make_tables(contexts, roster, source_hashes)
        tables.update(table)
        write_json(out/(name+'_pose_receipts.json'),receipt)
        candidate, timeline = replay(contexts, forecasts(contexts,head,None,None,feature_loader=loader),labels,threshold)
        reference, _ = replay(contexts,current_scores(contexts),labels,manifest['baseline_threshold'])
        if reference != reference_expected:
            raise ValueError('Baseline replay differs from original comparison')
        write_csv(out/(name+'_scores.csv'),timeline)
        diagnostics[name] = dict(interaction=candidate,current_stgcn=reference,
                                 original_stgcn=old['current_stgcn'],
                                 selected_rgb=old['mean_ranking_control'])
        print(name,candidate['contact_hits'],candidate['contact_sources'],candidate['negative_false_alarms'],flush=True)
    write_json(out/'comparison.json',dict(diagnostics=diagnostics,selected=selected,
        checkpoint_sha256=sha256(out/'candidate.pt'),test_sources_used=0,
        evaluation='Previously used full-recording diagnostics; frozen before replay'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=ROOT)
    parser.add_argument('--pose-index',type=Path,default=Path('outputs/data_quality_v1/train_index.json'))
    parser.add_argument('--tracking-root',type=Path)
    torch.set_num_threads(2)
    torch.manual_seed(73)
    args=parser.parse_args()
    run(args.out,args.manifest,args.pose_index,args.tracking_root)
