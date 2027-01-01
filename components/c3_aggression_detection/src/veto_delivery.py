"""Verify paced playback and compare full timelines to the earlier decisions."""
import csv
from pathlib import Path
import numpy as np
from src.foundation_io import sha256, write_csv
from src.entry_burst import read
from src import veto_monitor as vm

BASE = Path('outputs/entry_20261223')
ROOT = BASE/'paced'
CONTACTS = Path('outputs/first_contact_annotations_v2/redid_publisher_sources.csv')


def audit(directory, reference, source):
    meta = read(directory/'summary.json')
    old = read(reference/'summary.json')
    if not (meta['actor_only'] and meta['playback_paced'] and
            all(old[k]==meta[k] for k in ('fold','actor_checkpoint','video','decisions'))):
        raise ValueError('Run mismatch')
    if meta['video']!=sha256(Path('outputs/first_contact_full_v1/redid')/(source+'.avi')):
        raise ValueError('Wrong recording')
    with CONTACTS.open(encoding='utf-8-sig') as f:
        contact, = [float(r['first_contact_s']) for r in csv.DictReader(f) if r['source']==source]
    with (directory/'timeline.csv').open() as a, (reference/'timeline.csv').open() as b:
        rows = list(csv.DictReader(a))
        if len(rows)!=meta['decisions']:
            raise ValueError('Partial decode')
        for x,y in zip(rows,csv.DictReader(b),strict=True):
            if any(x[k]!=y[k] for k in ('frame','t','actor','V1','transition','burst','warning')):
                raise ValueError('Changed decision')
    lag = [float(r['elapsed'])-float(r['t']) for r in rows]
    if min(lag)<-1e-5:
        raise ValueError('Unpaced')
    emitted = [r for r in rows if r['warning']=='True']
    if [float(r['t']) for r in emitted]!=[w['t'] for w in meta['warnings']]:
        raise ValueError('Summary mismatch')
    first = emitted[0] if emitted else None
    return dict(run=directory.name,source=source,decisions=len(rows),contact=contact,
                warnings=len(emitted),media_lead=contact-float(first['t']) if first else None,
                delivery_lead=contact-float(first['elapsed']) if first else None,
                timely=bool(first and 1<=contact-float(first['elapsed'])<=3),
                lag95=float(np.percentile(lag,95)),lag_max=max(lag),scheduled=meta.get('scheduled'),
                current=meta.get('script')==sha256(vm.__file__))


def run():
    runs = []
    for num in ('010','005'):
        source = 'pos_'+num+'_small'
        hint = ROOT/(num+'_hint1')
        ref = BASE/'demo010_threads' if num=='010' else hint
        dirs = ([ref, BASE/'demo010_threads2', BASE/'demo010_threads3', ROOT/'010a']
                if num=='010' else [])+[hint, ROOT/(num+'_gated')]
        for path in dirs:
            runs.append(audit(path,ref,source))
    write_csv(ROOT/'delivery.csv',runs)
    print((ROOT/'delivery.csv').read_text())


if __name__ == '__main__':
    run()
