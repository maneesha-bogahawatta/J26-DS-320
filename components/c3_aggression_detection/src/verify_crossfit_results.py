"""Read-only verification of the offline study and aggregate clip summaries."""
import json
from collections import Counter
from pathlib import Path
import csv


def check():
    results = json.loads(Path('outputs/crossfit_cpu_v1/comparison.json').read_text())
    clips = json.loads(Path('outputs/clip_catalog_cpu_v1/annotations.json').read_text())
    with Path('data/foundation/v1/ubi_locked.csv').open(encoding='utf-8-sig') as f:
        locked = list(csv.DictReader(f))
    protected = {r['leakage_group'] for r in locked if r['split']=='test'}
    assert len(clips)==len({r['file'] for r in clips})
    assert all(r['preincident_label'] is None and not r['human_verified'] for r in clips)
    assert not protected.intersection(r['group'] for r in clips if r['dataset']=='UBI')
    print('clips',Counter((r['dataset'],r['split'],'error' in r) for r in clips))
    for dataset in ['RWF','RLVS','UBI']:
        selected = [r for r in clips if r['dataset']==dataset and 'error' not in r and
                    r['split'] in ('val','group_cv')]
        print(dataset,len(selected),Counter((r['weak'],r['provisional_clip']) for r in selected))
    for name,cohort in results.items():
        for dataset,entry in cohort.items():
            rows = entry['records']
            assert [r['source'] for r in rows]==[r['source'] for r in results['V1'][dataset]['records']]
            assert not any(r['source'].startswith('pos_') for r in rows)
            yes = [r for r in rows if r['proxy_time_s'] is not None]
            no = [r for r in rows if r['proxy_time_s'] is None]
            leads = [r['proxy_time_s']-r['warnings'][0] for r in yes if r['warnings']]
            assert sum(1<=lead<=3 for lead in leads)==entry['stats']['timely']
            assert sum(len(r['warnings']) for r in no)==entry['stats']['false_alarms']
            if dataset=='UBI':
                print(name, 'timely',sum(1<=t<=3 for t in leads),'stable under +/-0.1s',
                      sum(1.1<=t<=2.9 for t in leads),'controls',len(no))


if __name__=='__main__':
    check()
