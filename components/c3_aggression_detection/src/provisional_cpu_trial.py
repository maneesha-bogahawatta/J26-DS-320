"""Isolated research run. All AI annotations are provisional."""
import argparse
import copy
import json
from pathlib import Path

import torch
from src import redid_rgb_contact_pilot as p
from src.vjepa_contact_probe import LinearReadout
from src.audit_first_alarm import timing

ORIGINAL = Path('outputs/redid_split_first_v1')


def augment(fit, manifest, receipt, training, excluded, *, teacher_root=ORIGINAL):
    path = teacher_root/'experimental_head.pt'
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if (saved['source_manifest_sha256'] != p.sha256(p.SOURCE) or
            saved['embedding_receipt_sha256'] != p.sha256(p.EMBEDDINGS/'encoding.json') or
            saved['fit_ids'] != [c['video_id'] for c in fit]):
        raise ValueError('Teacher provenance changed')
    teacher = LinearReadout(saved['state']['mean'].numel()).eval()
    teacher.load_state_dict(saved['state'])
    rows = []
    ids = set(saved['fit_ids'] + saved['dev_ids'])
    for c in manifest['contexts']:
        key = c['video_id']
        if c['role'] != 'fit' or not key.startswith('f_'):
            continue
        if (key in ids or key not in training or c['group'] in excluded or
                training[key]['leakage_group'] != c['group']):
            raise ValueError('Source split conflict')
        ids.add(key)
        rows.append(copy.deepcopy(c))
    scores = p.forecasts(rows, teacher, p.EMBEDDINGS, receipt,
        feature_loader=lambda c, d, r: p.features_for(c, d, r, pose=False))
    annotations = []
    for c, values in zip(rows, scores, strict=True):
        for record, score in zip(c['records'], values, strict=True):
            record['train_target'] = None
            if score is None or c['onset'] is None or record['t_s'] >= c['onset']:
                continue
            weak = p.target(c['onset'] - record['t_s'])
            if weak == 1 and score >= .6 or weak == 0 and score <= .4:
                record['train_target'] = weak
            annotations.append(dict(video_id=c['video_id'], time_s=record['t_s'],
                ai_score=score, provisional=record['train_target']))
        if any(r['train_target'] is not None for r in c['records']):
            fit.append(c)
    if {a['provisional'] for a in annotations if a['provisional'] is not None} != {0, 1}:
        raise ValueError('Missing provisional class')
    return dict(status='provisional', human_verified=False, teacher_sha256=p.sha256(path),
                sources_scored=len(rows), source_ids=[c['video_id'] for c in rows], rows=annotations)


def compare(out):
    old, new = [json.loads((d/'results.json').read_text()) for d in (ORIGINAL, out)]
    if old['dev_ids'] != new['dev_ids']:
        raise ValueError('Development sources changed')
    for key, run in new['full_replays'].items():
        prior = old['full_replays'][key]
        for field in ('manifest_sha256', 'encoding_sha256', 'baseline'):
            if prior[field] != run[field]:
                raise ValueError('Replay changed: '+field)
    report = {}
    for name, data, policy in [('ST-GCN', new, 'baseline'), ('RGB', old, 'candidate'),
                               ('provisional', new, 'candidate')]:
        rows = [r for run in data['full_replays'].values() for r in run[policy]['sources']]
        ids = {r['source'] for r in rows}
        if len(ids) != len(rows) or ids.intersection(new['fit_ids']+new['dev_ids']):
            raise ValueError('Replay overlap')
        report[name] = timing(rows)
        print(name, report[name]['counts'], report[name]['alarms_per_hour'])
    p.write_json(out/'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    dest = parser.parse_args().out
    torch.set_num_threads(4)
    torch.manual_seed(42)
    p.run(dest, True, augment=augment)
    compare(dest)
