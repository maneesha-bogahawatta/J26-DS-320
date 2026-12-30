"""Compare caption proxy with catalog onset. Neither implies first contact."""
from pathlib import Path
import csv,json,math
from collections import Counter
from src.foundation_io import sha256,write_csv,write_json

OUT=Path('outputs/va30_alignment_v1')
ROOT=Path('data/uca_video_v1')
INDEX=Path('outputs/uca_video_v1/features/index.json')
HASHES={'videos.csv':'62f57de0599a37ba71229c47725b7ff4a4c0e1abf53f6cb1243c240f3ceff9e1',
        'events.json':'988efb2e0d2b6857e283be83b3c0d6d0ce29e0c9cbf897b1723a66fb626318bf',
        'corrections.json':'4ca155c2ea0ad6a9466e7fbb109744ab17122a7d498b9d3616d8fdf5f3eb7ab1',
        'hivau_train.json':'eef3357ccb5bfe446e3b7a88d8aedd18b32b2706fab928dfecf1cd81183b0369'}


def read(p):
    return json.loads(p.read_bytes())


def overlap(c,onset):
    if not all(math.isfinite(x) and x>=0 for x in (c,onset)):
        raise ValueError('Clock')
    lo=max(c,onset)-3
    hi=min(c,onset)-1
    return (lo,hi) if lo<hi else None


def audit():
    if any(sha256(OUT/k)!=h for k,h in HASHES.items()):
        raise ValueError('Catalog drift')
    with (OUT/'videos.csv').open(encoding='utf8') as f:
        videos={r['video_id']:r for r in csv.DictReader(f) if r['source']=='ucf'}
    raw=read(OUT/'hivau_train.json')
    events=read(OUT/'events.json')['videos']
    fixes={(r['video_id'],r['event_index']):r for r in read(OUT/'corrections.json')['corrections']}
    rows=[]
    for k,r in read(INDEX)['rows'].items():
        key='ucf/'+k
        meta=videos[key]
        event=events[key]
        c=r['boundary']
        fix=fixes.get((key,0),{})
        verdict=fix.get('verdict','unreviewed')
        source=raw.get(k)
        if (meta['official_split']!='train' or meta['duplicate_of'] or
            abs(float(meta['duration_sec'])-r['duration'])>.05 or float(meta['fps'])!=r['fps'] or
            sha256(ROOT/(k+'.mp4'))!=r['digest']):
            raise ValueError('Video mismatch '+key)
        original=None
        if source:
            original=min(s for s,e in source['events'])
            if source['fps']!=r['fps'] or abs(source['n_frames']/r['fps']-r['duration'])>.05:
                raise ValueError('Source mismatch')
        onset=float(meta['first_onset_sec']) if meta['first_onset_sec'] else None
        if onset is not None:
            if event['segments'][0][0]!=onset or onset!=fix.get('corrected_onset_sec',None) and onset!=original:
                raise ValueError('Provenance mismatch')
        interval=overlap(c,onset) if onset is not None else None
        if not source or onset is None or verdict in ('unclear','no_violence'):
            reason='missing_or_disputed'
        elif onset<3:
            reason='short'
        elif not interval:
            reason='disjoint'
        elif meta['category']!='Fighting':
            reason='outside_fighting'
        else:
            reason='eligible'
        rows.append(dict(key=k,digest=r['digest'],fps=r['fps'],category=meta['category'],
            caption=c,original=original,onset=onset,verdict=verdict,reason=reason,
            low=interval[0] if interval else None,high=interval[1] if interval else None,
            after=onset is not None and c-3>=onset))
    if len(rows)!=35 or len({r['digest'] for r in rows})!=35:
        raise ValueError('Roster')
    write_csv(OUT/'alignment.csv',rows)
    report=dict(inputs=HASHES,index=sha256(INDEX),code=sha256(__file__),
        reasons=dict(Counter(r['reason'] for r in rows)),onsets=sum(r['onset'] is not None for r in rows),
        after=sum(r['after'] for r in rows),overlap=sum(r['low'] is not None for r in rows))
    print(report['reasons'],report['onsets'],report['after'],report['overlap'],flush=True)
    write_json(OUT/'alignment.json',report)
    return rows


if __name__=='__main__':
    audit()
