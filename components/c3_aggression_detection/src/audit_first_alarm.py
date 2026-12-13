"""Offline audit of saved full-recording results. No media or weights required."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from src.foundation_io import sha256


def timing(rows):
    counts = Counter()
    leads = {}
    seconds = 0.
    for row in rows:
        start, end = row['start_s'], row['end_s']
        times = row['warnings']
        if start != 0 or not math.isfinite(end) or end <= start or any(
                not start <= t < end for t in times) or times != sorted(set(times)):
            raise ValueError('Expected ordered alarms on a full recording starting at zero')
        contact = row['contact_s']
        if contact is None:
            seconds += end
            counts['control_alarms'] += len(times)
            continue
        if not 0 <= contact < end:
            raise ValueError('Invalid contact time')
        if contact < 3:
            counts['short_history'] += 1
            continue
        counts['events'] += 1
        offsets = [contact-t for t in times]
        lead = offsets[0] if offsets else None
        leads[row['source']] = lead
        counts['any_hit'] += any(1-1e-8 <= d <= 3+1e-8 for d in offsets)
        category = ('silent' if lead is None else 'premature' if lead > 3+1e-8
                    else 'late' if lead < 1-1e-8 else 'timely')
        counts[category] += 1
    n = counts['events']
    return dict(counts=dict(counts), first_leads_s=leads,
                first_recall=counts['timely']/n if n else None,
                repeat_only_hits=counts['any_hit']-counts['timely'],
                control_seconds=seconds,
                alarms_per_hour=3600*counts['control_alarms']/seconds if seconds else None,
                poisson_upper_95_if_zero=-math.log(.05)*3600/seconds
                if seconds and not counts['control_alarms'] else None)


def audit(path, splits):
    data = json.loads(path.read_text())
    roles = {}
    for role in ('fit_ids', 'dev_ids'):
        roles[role] = dict(Counter(splits[k] for k in data[role] if k.startswith(('n_', 'f_'))))
    runs = list(data['full_replays'].values())
    results = {}
    for policy in ('baseline', 'candidate', 'causal_change'):
        rows = [r for run in runs for r in run[policy]['sources']]
        ids = [r['source'] for r in rows]
        if len(set(ids)) != len(ids) or set(ids).intersection(data['fit_ids']+data['dev_ids']):
            raise ValueError('Repeated or reused replay source')
        results[policy] = timing(rows)
    return dict(input_sha256=sha256(path), ubi_original_roles=roles, policies=results,
                independent_validation=False, verified_cue_evaluation=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with Path('data/foundation/v1/ubi_locked.csv').open(encoding='utf-8-sig', newline='') as stream:
        splits = {r['video_id']: r['split'] for r in csv.DictReader(stream)}
    results = {name: audit(Path('outputs')/name/'results.json', splits)
               for name in ('redid_rgb_contact_pilot_v2', 'redid_rgb_contact_dance_v2',
                            'redid_split_first_v1')}
    with args.out.open('x') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    for name, result in results.items():
        print(name, result['ubi_original_roles'])
        for key, report in result['policies'].items():
            print(key, report['counts'], report['control_seconds'], report['poisson_upper_95_if_zero'])
