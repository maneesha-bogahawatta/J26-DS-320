"""Offline V1 data-only study. All additions are provisional."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import torch
from src import provisional_cpu_trial as trial
from src import provisional_pair_replay as paired
from src.contact_gpu_inputs import archive_context

p = trial.p
ROOT = Path('outputs/paired_data_cpu_v1')
SOURCE = ROOT/'inputs/benchmark.json'
FEATURES = ROOT/'features'
V1 = Path('outputs/provisional_cpu_trial_v1')


def prepare():
    original = paired.read(p.SOURCE)
    if p.sha256(p.LOCKED) != original['locked_manifest_sha256']:
        raise ValueError('Split changed')
    locked = p.load_locked(p.LOCKED)
    used = {c['group'] for c in original['contexts']}
    used.update(r['leakage_group'] for r in locked if r['split'] != 'train')
    seen = {r['content_sha256'] for r in locked if r['leakage_group'] in used}
    rgb = ROOT/'inputs/rgb'
    rgb.mkdir(parents=True, exist_ok=False)
    contexts, skipped = [], {}
    for row in locked:
        key = row['video_id']
        group = row['leakage_group']
        if row['split'] != 'train' or not key.startswith('f_') or group in used:
            continue
        intervals = json.loads(row['intervals'])
        if not intervals or row['annotation_status'] != 'weak' or row['content_sha256'] in seen:
            skipped[key] = 'no weak interval or duplicate'
            continue
        onset = min(t for t,_ in intervals)
        if onset < 6.5:
            skipped[key] = 'short history'
            continue
        video = cv2.VideoCapture(row['video'])
        fps = video.get(cv2.CAP_PROP_FPS)
        frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        if fps < 8 or abs(frames/fps-float(row['duration_s'])) > .1:
            raise ValueError(key)
        start = max(0, int((onset-7.6)*fps))
        records = [dict(t_s=i/fps, source_frame_number=i, segment_id=0, train_target=None)
                   for i in range(int((onset-6.4)*fps),int((onset-1.)*fps),round(.4*fps))]
        archive_context(rgb,{key:'export'},row,None,{'segment_id':[0],'frame_index':[start]},
                        dict(source_fps=fps,source_frames=frames),records)
        contexts.append(dict(video_id=key,group=group,onset=onset,records=records,
            role='fit',rgb_sha256=p.sha256(rgb/(key+'.npz')),content_sha256=row['content_sha256']))
        used.add(group)
        seen.add(row['content_sha256'])
    p.write_json(SOURCE,dict(schema=original['schema'],contexts=contexts,skipped=skipped,
                             locked_manifest_sha256=p.sha256(p.LOCKED)))
    print('New sources:',len(contexts),'excluded:',len(skipped),flush=True)
    subprocess.run([sys.executable,'-B','src/vjepa21_extract.py','--inputs',str(SOURCE.parent),
        '--repo',str(p.BASE/'meta_vjepa2'),'--weights',str(p.BASE/'vjepa21_encoder_range.safetensors'),
        '--out',str(FEATURES),'--device','cpu','--crop-size','128','--batch-size','4'],check=True)


def matched(records):
    """Only matched, timing-stable pairs. Omit ambiguous examples."""
    valid = [i for i,r in enumerate(records) if r['rgb'] is not None and r['v1'] is not None]
    pos = [i for i in valid if 1.35 <= records[i]['lead'] <= 2.65]
    neg = [i for i in valid if 3.35 <= records[i]['lead'] <= 6.25]
    choices = []
    for i in pos:
        for j in neg:
            gap = min(records[i][k]-records[j][k] for k in ('rgb','v1'))
            if gap >= .05 and min(records[i][k] for k in ('rgb','v1')) >= .5:
                choices.append((gap,i,j))
    if not choices:
        return {}
    _,i,j = max(choices)
    return {i:1,j:0}


def train(mode):
    version = 'data_' + mode
    out = Path('outputs/provisional_cpu_trial_'+version)
    if out.exists():
        raise FileExistsError(out)
    features, additions = {}, []
    bundle = paired.read(SOURCE)
    enc = paired.read(FEATURES/'encoding.json')
    if enc['input_manifest_sha256'] != p.sha256(SOURCE) or bundle['locked_manifest_sha256'] != p.sha256(p.LOCKED):
        raise ValueError('New data provenance mismatch')

    def augment(fit, manifest, receipt, training, excluded):
        annotations = trial.augment(fit,manifest,receipt,training,excluded)
        if annotations != paired.read(V1/'provisional.json'):
            raise ValueError('Original annotations changed')
        if any(enc[k]!=receipt[k] for k in ('model','weights_sha256','crop_size','upstream_rev','algorithm')):
            raise ValueError('Encoder changed')
        contexts = bundle['contexts']
        blocked = set(excluded) | {c['group'] for c in manifest['contexts']}
        for c in contexts:
            key = c['video_id']
            row = training[key]
            if (row['leakage_group'] != c['group'] or c['group'] in blocked or
                    row['content_sha256'] != c['content_sha256'] or
                    min(t for t,_ in json.loads(row['intervals'])) != c['onset'] or
                    any(r['t_s'] >= c['onset'] for r in c['records'])):
                raise ValueError('Invalid training source')
            blocked.add(c['group'])
            features[key] = p.features_for(c, FEATURES, enc, pose=False)
        predictions = {}
        for name, path in [('rgb',trial.ORIGINAL),('v1',V1)]:
            checkpoint = path/'experimental_head.pt'
            model = torch.load(checkpoint, map_location='cpu',weights_only=True)
            if set(features).intersection(model['fit_ids']+model['dev_ids']):
                raise ValueError('Duplicate teacher source')
            head = paired.LinearReadout(model['state']['mean'].numel()).eval()
            head.load_state_dict(model['state'])
            predictions[name] = p.forecasts(contexts,head,FEATURES,enc,
                feature_loader=lambda c,d,r:features[c['video_id']])
        proposals = []
        for ix,c in enumerate(contexts):
            key = c['video_id']
            group = [dict(video_id=key,time_s=r['t_s'],lead=c['onset']-r['t_s'],
                          rgb=predictions['rgb'][ix][i],v1=predictions['v1'][ix][i])
                     for i,r in enumerate(c['records'])]
            keep = matched(group)
            for i,r in enumerate(group):
                if r['rgb'] is None or r['v1'] is None:
                    r.update(provisional=None, skipped='incomplete input history')
                    continue
                weak = p.target(r['lead'])
                raw = weak if ((weak==1 and r['rgb']>=.6) or (weak==0 and r['rgb']<=.4)) else None
                r['provisional'] = keep.get(i) if mode=='paired' else raw
                c['records'][i]['train_target'] = r['provisional']
            proposals.extend(group)
            if any(r['provisional'] is not None for r in group):
                fit.append(c)
                additions.append(key)
        if not additions:
            raise ValueError('No eligible additions')
        annotations.update(new_source_ids=list(features),new_rows=proposals,mode=mode,
                           additions=additions, input_sha256=p.sha256(SOURCE),
                           v1_sha256=p.sha256(V1/'experimental_head.pt'))
        annotations['source_ids'].extend(features)
        annotations['sources_scored'] += len(features)
        return annotations

    torch.set_num_threads(4)
    torch.manual_seed(42)
    p.run(out, True, augment=augment, extra_features=features)
    paired.run(out/'paired.json',Path('outputs/fresh_proxy_trial_v2'),version,added=additions)


def fixed_comparison():
    """Hold V1's operating point constant for both data-only comparisons."""
    original = paired.read(p.SOURCE)
    control = paired.read(V1/'results.json')
    report = {}
    for mode in ('v1','data_plain','data_paired'):
        root = Path('outputs/provisional_cpu_trial_'+mode)
        model = torch.load(root/'experimental_head.pt', map_location='cpu', weights_only=True)
        head = paired.LinearReadout(model['state']['mean'].numel()).eval()
        head.load_state_dict(model['state'])
        rows = []
        for name in p.FULL_RUNS:
            folder = Path('outputs')/name
            source = folder/'inputs/benchmark.json'
            enc = paired.read(folder/'features/encoding.json')
            if p.sha256(source) != control['full_replays'][name]['manifest_sha256'] or enc['input_manifest_sha256'] != p.sha256(source):
                raise ValueError('Replay sources changed')
            contexts = paired.read(source)['contexts']
            labels = {c['video_id']:original['external_labels'].get(c['video_id'],
                      dict(kind='ubi_no_fight_control',contact_s=None)) for c in contexts}
            scores = p.forecasts(contexts,head,folder/'features',enc,
                                 feature_loader=lambda c,d,r:p.features_for(c,d,r,pose=False))
            result,_ = p.replay(contexts,scores,labels,control['development']['threshold'],scene_identity=True)
            rows.extend(result['sources'])
        report[mode] = trial.timing(rows)
        print(mode,report[mode]['counts'])
    with (ROOT/'fixed_comparison.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','plain','paired','fixed'])
    mode = parser.parse_args().mode
    if mode == 'prepare':
        prepare()
    elif mode == 'fixed':
        fixed_comparison()
    else:
        train(mode)
